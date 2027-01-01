package m2vconceal_test

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"strconv"
	"sync"
	"testing"
	"testing/fstest"
	"testing/iotest"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
)

func TestSliceWriter(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name   string
		t      m2vsyntax.PictureCodingType
		column int
		mbs    []mb
	}{
		{name: "I", t: m2vsyntax.PictureI, column: 3, mbs: []mb{intra, intra, intra}},
		{name: "P", t: m2vsyntax.PictureP, mbs: []mb{frame(mv(2, -3), nil), skip, field(*mv(4, -3), 1, *mv(5, 2), 0), intra, frame(mv(-64, 63), nil)}},
		{name: "B", t: m2vsyntax.PictureB, column: 40, mbs: []mb{frame(mv(3, 2), mv(-6, -4)), skip, frame(nil, mv(1, 0))}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			p := syntax(tc.t, 90)
			var s m2vsyntax.Slice
			require.NoError(t, s.Parse(slice(p, 4, tc.column, tc.mbs...), p))
			require.Len(t, s.Macroblocks, len(tc.mbs))
			for i, m := range tc.mbs {
				got := s.Macroblocks[i]
				assert.Equal(t, tc.column+i, got.Column)
				assert.Equal(t, m.skipped, got.Skipped)
				assert.Equal(t, m.intra, got.Intra)
				if !m.skipped && !m.intra {
					assert.Equal(t, m.vectors, got.Vectors)
					assert.Equal(t, m.fieldSelect, got.FieldSelect)
				}
			}
		})
	}
}

func TestAnchor(t *testing.T) {
	t.Parallel()

	assert.Equal(t, uint8(state.AnchorUnknown), uint8(m2vconceal.AnchorUnknown))
	assert.Equal(t, uint8(state.AnchorYes), uint8(m2vconceal.AnchorYes))
	assert.Equal(t, uint8(state.AnchorNo), uint8(m2vconceal.AnchorNo))
}

func TestRecurrent(t *testing.T) {
	t.Parallel()

	none := m2vconceal.WithEmbedded(fstest.MapFS{})
	a := func(m model) (o m2vconceal.Option) {
		o = m2vconceal.WithWeights(bytes.NewReader(m.file()))
		return
	}
	b := func(m model) (o m2vconceal.Option) {
		o = m2vconceal.WithFrameWeights(bytes.NewReader(m.file()))
		return
	}
	testcases := []struct {
		name    string
		options []m2vconceal.Option
		want    bool
	}{
		{name: "plain model A", options: []m2vconceal.Option{none, a(plain)}},
		{name: "recurrent model A", options: []m2vconceal.Option{none, a(recurrent)}, want: true},
		{name: "plain models A and B", options: []m2vconceal.Option{none, a(plain), b(plainB)}},
		{name: "recurrent model B with plain model A", options: []m2vconceal.Option{none, a(plain), b(recurrentB)}, want: true},
		{name: "embedded recurrent model B with plain model A", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.PathB: {Data: recurrentB.file()}}), a(plain)}, want: true},
		{name: "recurrent model A with plain model B", options: []m2vconceal.Option{none, a(recurrent), b(plainB)}, want: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e, err := m2vconceal.New(tc.options...)
			require.NoError(t, err)
			assert.Equal(t, tc.want, e.Recurrent())
		})
	}
}

func TestNew(t *testing.T) {
	t.Parallel()

	fixture, err := os.ReadFile("testdata/nn/c8-9x7.m2vcnn")
	require.NoError(t, err)
	fixtureB, err := os.ReadFile("testdata/nn/b24-9x7.m2vcnn")
	require.NoError(t, err)
	_, statErr := fs.Stat(weights.Files, weights.Path)
	embedded := !errors.Is(statErr, fs.ErrNotExist)
	_, statErr = fs.Stat(weights.Files, weights.PathB)
	embeddedB := !errors.Is(statErr, fs.ErrNotExist)
	a := func(m model) (o m2vconceal.Option) {
		o = m2vconceal.WithWeights(bytes.NewReader(m.file()))
		return
	}
	b := func(m model) (o m2vconceal.Option) {
		o = m2vconceal.WithFrameWeights(bytes.NewReader(m.file()))
		return
	}
	schemaB1, channelsB33, mixedB, labelB := plainB, plainB, recurrentB, plainB
	schemaB1.schema = 1
	channelsB33.channels = 33
	mixedB.scalars = 20
	labelB.labelThreshold = 4
	none := m2vconceal.WithEmbedded(fstest.MapFS{})
	bad := func(m model) (r io.Reader) {
		r = bytes.NewReader(m.file())
		return
	}
	schema2, channels20, mixed, mixed2 := plain, plain, plain, recurrent
	schema2.schema = 2
	channels20.channels = 20
	mixed.channels = 22
	mixed2.channels = 21
	label4, label8 := plain, recurrent
	label4.labelThreshold = 4
	label8.labelThreshold = 8.0001
	testcases := []struct {
		name      string
		options   []m2vconceal.Option
		noModel   bool
		invalid   bool
		threshold float32
		// frames reports that the Estimator has model B.
		frames bool
	}{
		{name: "plain", options: []m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader(plain.file()))}, threshold: 0.25, frames: embeddedB},
		{name: "recurrent", options: []m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader(recurrent.file()))}, threshold: 0.5, frames: embeddedB},
		{name: "fixture with parallelism", options: []m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader(fixture)), m2vconceal.WithParallelism(4)}, threshold: 0.5, frames: embeddedB},
		{name: "nil option and parallelism below 1", options: []m2vconceal.Option{nil, m2vconceal.WithParallelism(-3), m2vconceal.WithWeights(bytes.NewReader(fixture))}, threshold: 0.5, frames: embeddedB},
		{name: "embedded file system without a model", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{})}, noModel: true},
		{name: "embedded file system with a model", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}})}, threshold: 0.25},
		{name: "nil weights keep the embedded ones", options: []m2vconceal.Option{m2vconceal.WithWeights(nil), m2vconceal.WithEmbedded(fstest.MapFS{})}, noModel: true},
		{name: "weights override the embedded ones", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{}), m2vconceal.WithWeights(bytes.NewReader(fixture))}, threshold: 0.5},
		{name: "garbage", options: []m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader([]byte("not a weights file")))}, invalid: true},
		{name: "truncated", options: []m2vconceal.Option{m2vconceal.WithWeights(bytes.NewReader(fixture[:len(fixture)-8]))}, invalid: true},
		{name: "read error", options: []m2vconceal.Option{m2vconceal.WithWeights(iotest.ErrReader(errors.New("broken disk")))}, invalid: true},
		{name: "another feature schema", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(schema2))}, invalid: true},
		{name: "20 channels", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(channels20))}, invalid: true},
		{name: "22 channels with 16 scalars", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(mixed))}, invalid: true},
		{name: "21 channels with 17 scalars", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(mixed2))}, invalid: true},
		{name: "another label threshold", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(label4))}, invalid: true},
		{name: "label threshold just above 8", options: []m2vconceal.Option{m2vconceal.WithWeights(bad(label8))}, invalid: true},
		{name: "default", noModel: !embedded, frames: embeddedB},
		{name: "model B", options: []m2vconceal.Option{none, a(plain), b(plainB)}, threshold: 0.25, frames: true},
		{name: "recurrent model B", options: []m2vconceal.Option{none, a(plain), b(recurrentB)}, threshold: 0.25, frames: true},
		{name: "fixture of model B with parallelism", options: []m2vconceal.Option{none, a(recurrent), m2vconceal.WithFrameWeights(bytes.NewReader(fixtureB)), m2vconceal.WithParallelism(3)}, threshold: 0.5, frames: true},
		{name: "embedded model B", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}, weights.PathB: {Data: fixtureB}})}, threshold: 0.25, frames: true},
		{name: "embedded model B with given model A", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.PathB: {Data: fixtureB}}), a(recurrent)}, threshold: 0.5, frames: true},
		{name: "given model B with embedded model A", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}}), b(plainB)}, threshold: 0.25, frames: true},
		{name: "model B without model A", options: []m2vconceal.Option{none, b(plainB)}, noModel: true},
		{name: "embedded model B without model A", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.PathB: {Data: fixtureB}})}, noModel: true},
		{name: "nil frame weights keep the embedded ones", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}, weights.PathB: {Data: fixtureB}}), m2vconceal.WithFrameWeights(nil)}, threshold: 0.25, frames: true},
		{name: "corrupt embedded model B", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}, weights.PathB: {Data: fixtureB[:100]}})}, invalid: true},
		{name: "given model B overrides a corrupt embedded one", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}, weights.PathB: {Data: fixtureB[:100]}}), b(plainB)}, threshold: 0.25, frames: true},
		{name: "embedded model A as model B", options: []m2vconceal.Option{m2vconceal.WithEmbedded(fstest.MapFS{weights.Path: {Data: plain.file()}, weights.PathB: {Data: plain.file()}})}, invalid: true},
		{name: "model B as model A", options: []m2vconceal.Option{none, a(plainB)}, invalid: true},
		{name: "model A as model B", options: []m2vconceal.Option{none, a(plain), b(recurrent)}, invalid: true},
		{name: "model B of feature schema 1", options: []m2vconceal.Option{none, a(plain), b(schemaB1)}, invalid: true},
		{name: "model B with 33 channels", options: []m2vconceal.Option{none, a(plain), b(channelsB33)}, invalid: true},
		{name: "model B with 35 channels and 20 scalars", options: []m2vconceal.Option{none, a(plain), b(mixedB)}, invalid: true},
		{name: "model B of another label threshold", options: []m2vconceal.Option{none, a(plain), b(labelB)}, invalid: true},
		{name: "garbage frame weights", options: []m2vconceal.Option{none, a(plain), m2vconceal.WithFrameWeights(bytes.NewReader([]byte("garbage")))}, invalid: true},
		{name: "read error of frame weights", options: []m2vconceal.Option{none, a(plain), m2vconceal.WithFrameWeights(iotest.ErrReader(errors.New("broken disk")))}, invalid: true},
		{name: "invalid model A with model B", options: []m2vconceal.Option{none, a(label4), b(plainB)}, invalid: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e, err := m2vconceal.New(tc.options...)
			assert.Equal(t, tc.noModel, errors.Is(err, m2vconceal.ErrNoModel), "%v", err)
			assert.Equal(t, tc.invalid, errors.Is(err, m2vconceal.ErrInvalidWeights), "%v", err)
			if tc.noModel || tc.invalid {
				assert.Nil(t, e)
				return
			}
			require.NoError(t, err)
			if tc.threshold > 0 {
				assert.Equal(t, tc.threshold, e.Threshold())
			}
			assert.Equal(t, tc.frames, e.TakesFrames())
		})
	}
}

// step is a call of the test sequences: a picture to estimate, or a call of
// Skip or Reset.
type step struct {
	// shot is the picture to estimate.
	shot shot
	// skip passes a picture of the given frames (PTS and DTS) to Skip with
	// anchor.
	skip       bool
	skipFrame  int
	anchor     m2vconceal.Anchor
	skipNoTime bool
	// reset calls Reset.
	reset bool
	// index, displayed, lost and reach are what the result must tell; lost
	// and reach list rows that are all 1, the others being 0.
	index       int
	displayed   bool
	lost, reach []int
}

// run passes the steps to e and returns the results of the pictures. With
// intact, pictures without lost rows go to EstimateIntact.
func run(t *testing.T, e *m2vconceal.Estimator, width int, height int, steps []step, intact bool) (results []m2vconceal.Result) {
	t.Helper()
	for i, s := range steps {
		switch {
		case s.reset:
			e.Reset()
			continue
		case s.skip:
			pts, dts := base+int64(s.skipFrame)*period, base+int64(s.skipFrame-3)*period
			if s.skipNoTime {
				pts, dts = -1, -1
			}
			e.Skip(pts, dts, s.anchor)
			continue
		}
		estimate := e.Estimate
		if intact && len(s.shot.lost) == 0 {
			estimate = e.EstimateIntact
		}
		r, err := estimate(s.shot.picture(width, height))
		require.NoError(t, err, "step %d", i)
		assert.Equal(t, s.index, r.Index, "step %d", i)
		assert.Equal(t, s.shot.t, r.CodingType, "step %d", i)
		assert.Equal(t, s.shot.frame, r.TemporalReference, "step %d", i)
		assert.Equal(t, base+int64(s.shot.frame)*period, r.PTS, "step %d", i)
		assert.Equal(t, s.displayed, r.Displayed, "step %d", i)
		// The maps have values exactly if the picture has damage.
		n := 0
		if len(s.lost)+len(s.reach) > 0 {
			n = width * height
		}
		for _, m := range []m2vconceal.Map{r.Visible, r.Lost, r.Reach} {
			assert.Equal(t, width, m.Width)
			assert.Equal(t, height, m.Height)
			assert.Len(t, m.Values, n, "step %d", i)
		}
		assert.Equal(t, rows(width, height, s.lost...), dense(r.Lost), "lost of step %d", i)
		assert.Equal(t, rows(width, height, s.reach...), dense(r.Reach), "reach of step %d", i)
		for j, v := range r.Visible.Values {
			if r.Reach.Values[j] == 0 {
				assert.Zero(t, v, "visible outside reach, step %d, macroblock %d", i, j)
				continue
			}
			assert.Greater(t, v, float32(0), "step %d, macroblock %d", i, j)
			assert.Less(t, v, float32(1), "step %d, macroblock %d", i, j)
		}
		results = append(results, r)
	}
	return
}

// drift predicts the macroblocks forward with small vectors of frame and
// field prediction, and codes some intra.
func drift(column int, row int) (m mb) {
	m = frame(mv(int16(column%3-1), int16(row%2)), nil)
	switch {
	case column%5 == 1:
		m = field(*mv(1, 0), 1, *mv(-1, 0), 0)
	case column%5 == 3:
		m = intra
	}
	return
}

// down predicts every macroblock forward from 16 lines further down.
func down(int, int) (m mb) {
	m = frame(mv(0, 32), nil)
	return
}

func TestEstimate_Sequences(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	i0 := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}
	p3 := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0}
	b1 := shot{t: m2vsyntax.PictureB, frame: 1, dts: -1}
	b2 := shot{t: m2vsyntax.PictureB, frame: 2, dts: -1}
	p6 := shot{t: m2vsyntax.PictureP, frame: 6, dts: 3}
	lostI := i0
	lostI.lost = []int{1}
	allLost := i0
	allLost.lost = []int{0, 1, 2, 3}
	p6Down := p6
	p6Down.mb = down
	p3Lost := p3
	p3Lost.lost = []int{3}
	p3Moving := p3
	p3Moving.mb = drift
	b1Moving := b1
	b1Moving.mb = drift
	p6Lost := p6
	p6Lost.lost = []int{2}
	p6Lost.mb = drift
	i9Lost := shot{t: m2vsyntax.PictureI, frame: 9, dts: 6, lost: []int{1}}
	testcases := []struct {
		name  string
		steps []step
	}{
		{
			name: "I P B B P with a lost row in I, followed along a vector",
			steps: []step{
				{shot: lostI, index: 0, displayed: true, lost: []int{1}, reach: []int{1}},
				{shot: p3, index: 1, displayed: true, reach: []int{1}},
				{shot: b1, index: 2, displayed: true, reach: []int{1}},
				{shot: b2, index: 3, displayed: true, reach: []int{1}},
				{shot: p6Down, index: 4, displayed: true, reach: []int{0}},
			},
		},
		{
			name: "damage after intact pictures is concealed from them",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: p3Moving, index: 1, displayed: true},
				{shot: b1Moving, index: 2, displayed: true},
				{shot: p6Lost, index: 3, displayed: true, lost: []int{2}, reach: []int{2}},
				{shot: shot{t: m2vsyntax.PictureB, frame: 4, dts: -1, lost: []int{0}}, index: 4, displayed: true, lost: []int{0}, reach: []int{0, 2}},
				{shot: i9Lost, index: 5, displayed: true, lost: []int{1}, reach: []int{1}},
			},
		},
		{
			name: "I after an intact P takes its activity",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: p3Moving, index: 1, displayed: true},
				{shot: shot{t: m2vsyntax.PictureI, frame: 6, dts: 3, lost: []int{1, 2}}, index: 2, displayed: true, lost: []int{1, 2}, reach: []int{1, 2}},
			},
		},
		{
			name: "intact pictures skip the network",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: p3, index: 1, displayed: true},
				{shot: b1, index: 2, displayed: true},
			},
		},
		{
			name: "lost row in P reaches the B pictures before it",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: p3Lost, index: 1, displayed: true, lost: []int{3}, reach: []int{3}},
				{shot: b1, index: 2, displayed: true, reach: []int{3}},
			},
		},
		{
			name: "leading B before any reference picture is not displayed",
			steps: []step{
				{shot: b1, index: 0},
				{shot: i0, index: 1, displayed: true},
			},
		},
		{
			name: "picture without intact slices is not displayed",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{0, 1, 2, 3}}, index: 1, lost: []int{0, 1, 2, 3}},
				// The P picture was not decoded, so the B picture has no
				// reference picture decoded before the newer one.
				{shot: b1, index: 2},
			},
		},
		{
			name: "I without intact slices",
			steps: []step{
				{shot: allLost, index: 0, lost: []int{0, 1, 2, 3}},
			},
		},
		{
			name: "skipped reference picture damages the P after it",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{skip: true, skipFrame: 3, anchor: m2vconceal.AnchorYes},
				{shot: p6, index: 2, displayed: true, reach: []int{0, 1, 2, 3}},
			},
		},
		{
			name: "skipped picture of unknown type is taken as a reference picture",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{skip: true, skipNoTime: true, anchor: m2vconceal.AnchorUnknown},
				{shot: p6, index: 2, displayed: true, reach: []int{0, 1, 2, 3}},
			},
		},
		{
			name: "skipped B picture changes nothing but the index",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{skip: true, skipFrame: 1, anchor: m2vconceal.AnchorNo},
				{shot: p3, index: 2, displayed: true},
			},
		},
		{
			name: "Reset makes the references unknown and restarts the index",
			steps: []step{
				{shot: i0, index: 0, displayed: true},
				{shot: p3, index: 1, displayed: true},
				{reset: true},
				{shot: p6, index: 0, displayed: true, reach: []int{0, 1, 2, 3}},
				{shot: shot{t: m2vsyntax.PictureB, frame: 4, dts: -1}, index: 1, displayed: true, reach: []int{0, 1, 2, 3}},
				{shot: shot{t: m2vsyntax.PictureI, frame: 9, dts: 6}, index: 2, displayed: true},
			},
		},
	}
	for _, tc := range testcases {
		for _, m := range []model{plain, recurrent} {
			t.Run(tc.name+"/"+strconv.Itoa(m.channels), func(t *testing.T) {
				t.Parallel()

				thorough := m.estimator()
				m2vconceal.SetThorough(thorough, true)
				want := run(t, thorough, width, height, tc.steps, false)
				assert.Equal(t, want, run(t, m.estimator(), width, height, tc.steps, false), "quiet path")
				assert.Equal(t, want, run(t, m.estimator(), width, height, tc.steps, true), "EstimateIntact")
			})
		}
	}
}

func TestEstimate_Errors(t *testing.T) {
	t.Parallel()

	valid := func() (p *m2vconceal.Picture) {
		p = shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(5, 4)
		return
	}
	change := func(f func(p *m2vconceal.Picture)) (p *m2vconceal.Picture) {
		p = valid()
		f(p)
		return
	}
	testcases := []struct {
		name        string
		picture     *m2vconceal.Picture
		invalid     bool
		unsupported bool
	}{
		{name: "nil", invalid: true},
		{name: "no rows", picture: change(func(p *m2vconceal.Picture) { p.MBHeight = 0 }), invalid: true},
		{name: "negative height", picture: change(func(p *m2vconceal.Picture) { p.Height = -1 }), invalid: true},
		{name: "height above the rows", picture: change(func(p *m2vconceal.Picture) { p.Height = 65 }), invalid: true},
		{name: "height two rows below", picture: change(func(p *m2vconceal.Picture) { p.Height = 32 }), invalid: true},
		{name: "temporal_reference 1024", picture: change(func(p *m2vconceal.Picture) { p.TemporalReference = 1024 }), invalid: true},
		{name: "negative temporal_reference", picture: change(func(p *m2vconceal.Picture) { p.TemporalReference = -1 }), invalid: true},
		{name: "negative frame period", picture: change(func(p *m2vconceal.Picture) { p.FramePeriod = -1 }), invalid: true},
		{name: "PTS -2", picture: change(func(p *m2vconceal.Picture) { p.PTS = -2 }), invalid: true},
		{name: "PTS of 34 bits", picture: change(func(p *m2vconceal.Picture) { p.PTS = maxTimestamp + 1 }), invalid: true},
		{name: "DTS of 34 bits", picture: change(func(p *m2vconceal.Picture) { p.DTS = maxTimestamp + 1 }), invalid: true},
		{name: "negative slice row", picture: change(func(p *m2vconceal.Picture) { p.Slices[2].Row = -1 }), invalid: true},
		{name: "slice row 175", picture: change(func(p *m2vconceal.Picture) { p.Slices[2].Row = 175 }), invalid: true},
		{name: "field picture", picture: change(func(p *m2vconceal.Picture) { p.Syntax.Structure = m2vsyntax.TopField }), unsupported: true},
		{name: "4:2:2", picture: change(func(p *m2vconceal.Picture) { p.Syntax.ChromaFormat = m2vsyntax.Chroma422 }), unsupported: true},
		{name: "D picture", picture: change(func(p *m2vconceal.Picture) { p.Syntax.CodingType = 4 }), unsupported: true},
		{name: "no columns", picture: change(func(p *m2vconceal.Picture) { p.Syntax.MBWidth = 0 }), unsupported: true},
		{name: "176 rows", picture: change(func(p *m2vconceal.Picture) { p.MBHeight = 176 }), unsupported: true},
	}
	for _, tc := range testcases {
		for _, intact := range []bool{false, true} {
			t.Run(tc.name+"/intact="+strconv.FormatBool(intact), func(t *testing.T) {
				t.Parallel()

				e := plain.estimator()
				estimate := e.Estimate
				if intact {
					// After an I picture, so that EstimateIntact would take
					// the picture without parsing it.
					estimate = e.EstimateIntact
					_, err := e.Estimate(shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(5, 4))
					require.NoError(t, err)
				}
				r, err := estimate(tc.picture)
				assert.Equal(t, tc.invalid, errors.Is(err, m2vconceal.ErrInvalidPicture), "%v", err)
				assert.Equal(t, tc.unsupported, errors.Is(err, m2vconceal.ErrUnsupported), "%v", err)
				assert.Equal(t, m2vconceal.Result{}, r)
				// The Estimator is unchanged: the next picture gets the next
				// index, and a B picture in front of a reference picture is
				// still not displayed.
				r, err = e.Estimate(shot{t: m2vsyntax.PictureB, frame: 1, dts: -1}.picture(5, 4))
				require.NoError(t, err)
				index := 0
				if intact {
					index = 1
				}
				assert.Equal(t, index, r.Index)
				assert.False(t, r.Displayed)
			})
		}
	}
}

func TestEstimate_Accepted(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name   string
		change func(p *m2vconceal.Picture)
		lost   []int
	}{
		{name: "unknown height and time stamps", change: func(p *m2vconceal.Picture) { p.Height, p.PTS, p.DTS, p.FramePeriod = 0, -1, -1, 0 }},
		{name: "interlaced 1080 lines in 68 rows", change: func(p *m2vconceal.Picture) { p.Height = 16*p.MBHeight - 31 }},
		{name: "greatest time stamps and temporal_reference", change: func(p *m2vconceal.Picture) {
			p.PTS, p.DTS, p.TemporalReference = maxTimestamp, maxTimestamp, maxTemporalReference
		}},
		{name: "slice below the picture is ignored", change: func(p *m2vconceal.Picture) { p.Slices[2].Row = maxSliceRow }, lost: []int{2}},
		{name: "slice that does not parse is lost", change: func(p *m2vconceal.Picture) { p.Slices[1].Data = []byte{0} }, lost: []int{1}},
		{name: "slices may be missing", change: func(p *m2vconceal.Picture) { p.Slices = p.Slices[:3] }, lost: []int{3}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			p := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(5, 4)
			tc.change(p)
			r, err := plain.estimator().Estimate(p)
			require.NoError(t, err)
			assert.Equal(t, rows(5, 4, tc.lost...), dense(r.Lost))
			assert.Equal(t, rows(5, 4, tc.lost...), dense(r.Reach))
		})
	}
}

func TestEstimate_Recurrent(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	lostI := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{1}}
	p3 := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{3}}
	testcases := []struct {
		name  string
		model model
		// fromI reports that the values of the I picture are its estimate;
		// they are its reach otherwise.
		fromI bool
	}{
		{name: "recurrent model sets the values from its estimate", model: recurrent, fromI: true},
		{name: "plain model keeps the reach as values", model: plain},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			e := tc.model.estimator()
			var inputs []inspect.Input
			inspect.Attach(e, func(in *inspect.Input) {
				c := *in
				c.X, c.S, c.Mask, c.P = append([]float32(nil), in.X...), append([]float32(nil), in.S...), append([]bool(nil), in.Mask...), append([]float32(nil), in.P...)
				inputs = append(inputs, c)
			})
			ri, err := e.Estimate(lostI.picture(width, height))
			require.NoError(t, err)
			rp, err := e.Estimate(p3.picture(width, height))
			require.NoError(t, err)
			require.Len(t, inputs, 2)
			n := width * height
			for i, in := range inputs {
				assert.Equal(t, width, in.Width)
				assert.Equal(t, height, in.Height)
				assert.Len(t, in.X, feature.Channels*n)
				assert.Len(t, in.S, feature.Scalars)
				assert.Equal(t, []m2vconceal.Result{ri, rp}[i].Visible.Values, in.P)
			}
			// The P picture predicts with zero vectors, so each macroblock in
			// reach carries the value of the macroblock at its position in
			// the I picture; its lost row conceals from the same position.
			prop := inputs[1].X[feature.ChannelPropValue*n : (feature.ChannelPropValue+1)*n]
			for i := range n {
				want := ri.Reach.Values[i]
				if tc.fromI {
					want = f16.Round(ri.Visible.Values[i])
				}
				if rp.Reach.Values[i] == 0 {
					want = 0
				}
				assert.Equal(t, want, prop[i], "macroblock %d", i)
			}
			assert.Equal(t, rows(width, height, 1, 3), rp.Reach.Values)
			if tc.fromI {
				assert.NotEqual(t, ri.Reach.Values[width:2*width], prop[width:2*width])
			}
			inspect.Attach(e, nil)
			_, err = e.Estimate(shot{t: m2vsyntax.PictureB, frame: 1, dts: -1}.picture(width, height))
			require.NoError(t, err)
			assert.Len(t, inputs, 2)
		})
	}
}

// sequence returns pictures of a group of pictures I P B B P B B of width by
// height macroblocks with lost rows and vectors.
func sequence(width int, height int) (shots []shot) {
	moving := func(column int, row int) (m mb) {
		m = frame(mv(int16(column%7-3), int16(row%5*3-6)), nil)
		if column%6 == 2 {
			m = field(*mv(3, -1), 1, *mv(-2, 2), 0)
		}
		if column%9 == 4 {
			m = intra
		}
		return
	}
	shots = []shot{
		{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{2, 3}},
		{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{height - 1}, mb: moving},
		{t: m2vsyntax.PictureB, frame: 1, dts: -1},
		{t: m2vsyntax.PictureB, frame: 2, dts: -1, lost: []int{0}},
		{t: m2vsyntax.PictureP, frame: 6, dts: 3, mb: moving},
		{t: m2vsyntax.PictureB, frame: 4, dts: -1},
	}
	return
}

// estimateAll estimates the pictures and returns the results.
func estimateAll(e *m2vconceal.Estimator, width int, height int, shots []shot) (results []m2vconceal.Result, err error) {
	for _, s := range shots {
		var r m2vconceal.Result
		if r, err = e.Estimate(s.picture(width, height)); err != nil {
			return
		}
		results = append(results, r)
	}
	return
}

func TestEstimate_Parallelism(t *testing.T) {
	t.Parallel()

	const width, height = 11, 14
	shots := sequence(width, height)
	for _, m := range []model{plain, recurrent} {
		want, err := estimateAll(m.estimator(), width, height, shots)
		require.NoError(t, err)
		for _, n := range []int{2, 4, 200} {
			t.Run(strconv.Itoa(m.channels)+"/"+strconv.Itoa(n), func(t *testing.T) {
				t.Parallel()

				got, err := estimateAll(m.estimator(m2vconceal.WithParallelism(n)), width, height, shots)
				require.NoError(t, err)
				assert.Equal(t, want, got)
			})
		}
	}
}

// TestEstimate_Concurrent runs Estimators of the same weights on separate
// goroutines, as callers that estimate several streams do; run it with -race.
func TestEstimate_Concurrent(t *testing.T) {
	t.Parallel()

	const width, height = 9, 6
	shots := sequence(width, height)
	file := recurrent.file()
	want, err := estimateAll(recurrent.estimator(), width, height, shots)
	require.NoError(t, err)
	var wg sync.WaitGroup
	results := make([][]m2vconceal.Result, 4)
	errs := make([]error, len(results))
	for i := range results {
		wg.Go(func() {
			var e *m2vconceal.Estimator
			if e, errs[i] = m2vconceal.New(m2vconceal.WithWeights(bytes.NewReader(file)), m2vconceal.WithParallelism(i+1)); errs[i] != nil {
				return
			}
			results[i], errs[i] = estimateAll(e, width, height, shots)
		})
	}
	wg.Wait()
	for i := range results {
		require.NoError(t, errs[i])
		assert.Equal(t, want, results[i])
	}
}

func TestEstimate_FreshMaps(t *testing.T) {
	t.Parallel()

	const width, height = 5, 4
	e := plain.estimator()
	first, err := e.Estimate(shot{t: m2vsyntax.PictureI, frame: 0, dts: -1, lost: []int{1}}.picture(width, height))
	require.NoError(t, err)
	kept := append([]float32(nil), first.Visible.Values...)
	second, err := e.Estimate(shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{0, 2}}.picture(width, height))
	require.NoError(t, err)
	assert.Equal(t, kept, first.Visible.Values)
	assert.NotEqual(t, first.Visible.Values, second.Visible.Values)
	second.Visible.Values[0] = 7
	assert.Equal(t, kept, first.Visible.Values)
}
