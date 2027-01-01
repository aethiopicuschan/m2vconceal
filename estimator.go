package m2vconceal

import (
	"errors"
	"fmt"
	"io"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// Anchor tells Skip whether a picture is a reference picture (an I or a P
// picture).
type Anchor uint8

// The answers to whether a picture is a reference picture. They have the
// values of internal/state, which Skip passes them to.
const (
	// AnchorUnknown means that it is not known. The picture is taken as a
	// reference picture, since a lost reference picture does more harm than
	// a lost B picture.
	AnchorUnknown Anchor = iota
	// AnchorYes means that it is an I or a P picture.
	AnchorYes
	// AnchorNo means that it is a B picture.
	AnchorNo
)

// init installs the inspection hook of the tools (internal/inspect).
func init() {
	inspect.Attach = func(estimator any, f inspect.Func) {
		estimator.(*Estimator).inspect = f
	}
}

// Estimator estimates how visibly broken the macroblocks of the pictures of
// one video stream are. It follows the reference pictures of the decoder, so
// it must see every picture of the stream in decode order, through Estimate,
// EstimateFrame, Skip or SkipFrame.
//
// An Estimator is not safe for concurrent use. Estimators are independent of
// each other: streams can be estimated in parallel, one Estimator each.
type Estimator struct {
	// a is model A.
	a network
	// b is model B, nil without its weights.
	b *network
	// pixel computes the features of the decoded frames for model B; nil
	// without model B.
	pixel *pixel.Computer
	// recurrent reports that a model takes the propagated values, which
	// the Estimator then sets from the output of the model that produced
	// each result.
	recurrent bool
	// auto computes the activity of the pictures.
	auto baseline.Auto
	// tracker follows the reference pictures and keeps their frames.
	tracker *state.Tracker
	// index is Result.Index of the next picture.
	index int
	// grid holds the macroblocks of the picture of a call, reused.
	grid grid.Grid
	// thorough turns the quiet path of estimate off, for the tests that
	// compare the two paths.
	thorough bool
	// slices, x, s, mask and values are buffers reused from picture to
	// picture: the slices for grid.Build, the channels and scalars of
	// model A (all of feature schema 1), its mask, and the values of a
	// reference picture.
	slices []grid.Slice
	x      []float32
	s      [feature.Scalars]float32
	mask   []bool
	values []float32
	// px and ps receive the pixel features of a picture, and xb and sb
	// the input of model B (all of feature.LayoutB).
	px, xb, sb []float32
	ps         [pixel.Scalars]float32
	// frame is the caller's frame during a call of EstimateFrame or
	// SkipFrame, and empty between calls, so that the Estimator does not
	// retain it.
	frame pixel.Frame
	// inspect, if not nil, receives the input of the network.
	inspect inspect.Func
}

// network is a model with what the Estimator needs to know of its weights.
type network struct {
	// model runs the network.
	model *nn.Model
	// threshold is the operating point of the model.
	threshold float32
	// channels and scalars are the numbers of channels and scalars the
	// model takes, prefixes of those of its layout.
	channels, scalars int
	// recurrent reports that the model takes the propagated values.
	recurrent bool
}

// New returns an Estimator that has seen no picture. It uses the weights of
// model A given with WithWeights, or else those embedded in the module, and
// returns an error that wraps ErrNoModel if there are none, or
// ErrInvalidWeights if they cannot be used. Model B, which EstimateFrame
// runs, is optional: New uses the weights given with WithFrameWeights, or
// else those embedded in the module, if any, and returns an error that
// wraps ErrInvalidWeights if they cannot be used.
func New(options ...Option) (e *Estimator, err error) {
	o := defaultOptions()
	for _, option := range options {
		if option != nil {
			option(&o)
		}
	}
	wa, err := load(o.weights, o.embedded, nn.ModelA, feature.LayoutA)
	if err != nil {
		return
	}
	wb, err := load(o.frameWeights, o.embeddedB, nn.ModelB, feature.LayoutB)
	if o.frameWeights == nil && errors.Is(err, ErrNoModel) {
		// Model B is optional.
		err = nil
	}
	if err != nil {
		return
	}
	e = &Estimator{a: newNetwork(wa, feature.LayoutA, o.parallelism), tracker: state.New()}
	e.recurrent = e.a.recurrent
	if wb != nil {
		e.b = new(newNetwork(wb, feature.LayoutB, o.parallelism))
		e.recurrent = e.recurrent || e.b.recurrent
		e.pixel = pixel.New(pixel.Options{Bands: o.parallelism})
		e.sb = make([]float32, feature.LayoutB.Scalars)
	}
	return
}

// load reads the weights of a model of the given kind from r, or else
// takes the embedded ones, and checks that they fit the layout
// (compatible).
func load(r io.Reader, embedded func() (w *nn.Weights, err error), kind string, layout feature.Layout) (w *nn.Weights, err error) {
	if r != nil {
		w, err = nn.Read(r)
	} else {
		w, err = embedded()
	}
	if err != nil {
		w = nil
		return
	}
	if err = compatible(&w.Header, kind, layout); err != nil {
		w = nil
	}
	return
}

// newNetwork returns the network of w, whose input has the layout, running
// in the given number of row bands.
func newNetwork(w *nn.Weights, layout feature.Layout, bands int) (n network) {
	h := &w.Header
	n = network{
		model:     nn.New(w, bands),
		threshold: float32(h.Threshold),
		channels:  h.Channels,
		scalars:   h.Scalars,
		recurrent: h.Channels == layout.Channels,
	}
	return
}

// labelThreshold is the threshold on the mean absolute luminance difference
// that defines what Result.Visible estimates.
const labelThreshold = 8

// compatible returns an error that wraps ErrInvalidWeights if a model with
// the header h is not of the kind wanted (nn.ModelA for WithWeights,
// nn.ModelB for WithFrameWeights), does not estimate what Result.Visible
// documents, or does not take the input of the layout: it must be trained
// on the label threshold labelThreshold, made for the feature schema of the
// layout, and take either all channels and scalars of the layout
// (recurrent) or all but the recurrent tail (Layout.NonRecurrent).
func compatible(h *nn.Header, kind string, layout feature.Layout) (err error) {
	channels, scalars := layout.NonRecurrent()
	var detail string
	switch {
	case h.Model != kind:
		detail = fmt.Sprintf("weights of model %s, want model %s (model A goes to WithWeights, model B to WithFrameWeights)", h.Model, kind)
	case h.LabelThreshold != labelThreshold:
		detail = fmt.Sprintf("model for the label threshold %v, want %d", h.LabelThreshold, labelThreshold)
	case h.FeatureSchema != layout.Schema:
		detail = fmt.Sprintf("model %s for feature schema %d, want %d", kind, h.FeatureSchema, layout.Schema)
	case h.Channels == layout.Channels && h.Scalars == layout.Scalars,
		h.Channels == channels && h.Scalars == scalars:
		return
	default:
		detail = fmt.Sprintf("model %s with %d input channels and %d scalars, want %d and %d, or %d and %d",
			kind, h.Channels, h.Scalars, channels, scalars, layout.Channels, layout.Scalars)
	}
	err = errors.Join(ErrInvalidWeights, errors.New(detail))
	return
}

// Threshold returns the operating point of model A on Result.Visible,
// chosen in training: Visible.Mask(Threshold()) gives the macroblocks model
// A calls visibly broken. Model B has its own; Result.Threshold gives that
// of the model that produced a result.
func (e *Estimator) Threshold() (t float32) {
	t = e.a.threshold
	return
}

// TakesFrames reports whether the Estimator has model B, so that
// EstimateFrame and SkipFrame use the frames they are given. Without it,
// they are Estimate and Skip, and a caller need not decode the stream or
// hold pictures back for their frames.
func (e *Estimator) TakesFrames() (ok bool) {
	ok = e.b != nil
	return
}

// Recurrent reports whether the Estimator carries its estimates of
// reference pictures on to the pictures that predict from them: whether
// model A or model B (if it has one) is recurrent. The values come from
// whichever model produced the result of a reference picture; a model that
// is not recurrent does not read them.
func (e *Estimator) Recurrent() (ok bool) {
	ok = e.recurrent
	return
}

// Estimate takes the next picture in decode order and estimates how visibly
// broken its macroblocks are with model A.
//
// It returns an error that wraps ErrInvalidPicture if p contradicts itself,
// and one that wraps ErrUnsupported if it is outside the scope of the
// package (see ErrUnsupported). In both cases the Estimator is unchanged; the
// caller passes the picture to Skip if the decoder decodes it.
//
// The network runs only for a picture that is displayed and has lost
// macroblocks or macroblocks the damage reaches; Visible is 0 for other
// pictures, and outside Reach. With a recurrent model, the Visible values of
// a reference picture, rounded to half precision, become the values that the
// tracking carries to the pictures predicted from it.
//
// A picture that the damage cannot reach (see Tracking) is noted without
// allocating, and its maps have no values (see Map). For other pictures,
// each call allocates the per-macroblock output of the tracking, about 0.2
// MB for a picture of 1080 lines, and, if the picture has damage, the three
// maps of the Result. A picture known to be intact costs less still with
// EstimateIntact, which does not parse it.
func (e *Estimator) Estimate(p *Picture) (r Result, err error) {
	r, err = e.estimate(p, nil)
	return
}

// EstimateFrame is Estimate for a picture whose decoded frame f the caller
// has: the decoder's output for exactly this picture, nil if there is none.
// Pictures still come in decode order, so the caller, which gets the frames
// in display order, pairs them to the coded pictures by their PTS and holds
// the pictures back until their frames are out (see the package
// documentation).
//
// Model B produces the result (Result.Model is ModelB) if the Estimator has
// it (TakesFrames), the picture is displayed, f fits the picture (see
// Frame), and the frames of the two reference pictures in front of it in
// decode order are known: those that EstimateFrame or SkipFrame got for
// them, with as many lines as f. Otherwise model A produces it, as Estimate
// does, without an error: when f is nil or does not fit, a reference picture
// went through Estimate or Skip or got no frame, after Reset, or for a
// picture that is not displayed. Estimate and EstimateFrame can be mixed.
//
// The Estimator keeps a copy of the frame of every reference picture it
// gets one for, damaged or not, and never retains f itself. With a
// recurrent model, the Visible values of a reference picture become the
// propagated values whichever model produced them.
func (e *Estimator) EstimateFrame(p *Picture, f *Frame) (r Result, err error) {
	r, err = e.estimate(p, f)
	return
}

// estimate is Estimate with the frame f of the picture, nil for none.
func (e *Estimator) estimate(p *Picture, f *Frame) (r Result, err error) {
	if err = p.check(); err != nil {
		return
	}
	e.slices = e.slices[:0]
	for _, s := range p.Slices {
		e.slices = append(e.slices, grid.Slice(s))
	}
	g := &e.grid
	err = grid.BuildInto(g, grid.Input{Syntax: p.Syntax, MBHeight: p.MBHeight, Slices: e.slices})
	// The buffer must not keep the caller's data alive.
	clear(e.slices)
	if err != nil {
		return
	}
	t := p.Syntax.CodingType
	sp := state.Picture{
		Grid:          g,
		CodingType:    t,
		TopFieldFirst: p.TopFieldFirst,
		PTS:           p.PTS,
		DTS:           p.DTS,
		FramePeriod:   p.FramePeriod,
	}
	r = Result{
		Index:             e.index,
		CodingType:        t,
		TemporalReference: p.TemporalReference,
		PTS:               p.PTS,
		Visible:           Map{Width: g.Width, Height: g.Height},
		Lost:              Map{Width: g.Width, Height: g.Height},
		Reach:             Map{Width: g.Width, Height: g.Height},
		Model:             ModelA,
		Threshold:         e.a.threshold,
	}
	if !e.thorough && e.tracker.Quiet(sp) {
		// The damage reaches nothing: only the reference pictures and the
		// activity change. B pictures leave the activity alone.
		if t != m2vsyntax.PictureB {
			e.auto.Score(g, t, p.PTS)
		}
		r.Displayed = e.tracker.StepQuiet(sp)
		e.index++
		e.frameOf(&r, f, g)
		e.frame = pixel.Frame{}
		return
	}
	score, activity, known := e.auto.Score(g, t, p.PTS)
	sp.Score = score
	o := e.tracker.Step(sp)
	r.Displayed = o.Displayed
	e.index++
	net := &e.a
	a1, a2 := e.frameOf(&r, f, g)
	if r.Model == ModelB {
		net = e.b
	}
	defer func() {
		e.frame = pixel.Frame{}
	}()
	n := g.Width * g.Height
	e.mask = grow(e.mask, n)
	damaged := false
	for i := range n {
		e.mask[i] = o.Lost[i] || o.Reach[i]
		damaged = damaged || e.mask[i]
	}
	if !damaged {
		return
	}
	r.Visible, r.Lost, r.Reach = newMap(g.Width, g.Height), newMap(g.Width, g.Height), newMap(g.Width, g.Height)
	for i := range n {
		r.Lost.Values[i] = flag(o.Lost[i])
		r.Reach.Values[i] = flag(o.Reach[i])
	}
	if !o.Displayed {
		return
	}
	e.x = grow(e.x, feature.Channels*n)
	if err = feature.Compute(g, &o, feature.Picture{CodingType: t, Activity: activity, ActivityKnown: known}, e.x, e.s[:]); err != nil {
		return
	}
	x, s := e.x, e.s[:]
	if net == e.b {
		e.px = grow(e.px, pixel.Channels*n)
		e.xb = grow(e.xb, feature.LayoutB.Channels*n)
		if err = e.pixel.Compute(&e.frame, a1, a2, g.Width, g.Height, e.px, e.ps[:]); err != nil {
			return
		}
		if err = feature.LayoutB.Assemble(e.xb, e.sb, e.x, e.s[:], e.px, e.ps[:], n, true); err != nil {
			return
		}
		x, s = e.xb, e.sb
	}
	if err = net.model.Forward(g.Height, g.Width, x[:net.channels*n], s[:net.scalars], e.mask, r.Visible.Values); err != nil {
		return
	}
	if e.inspect != nil {
		e.inspect(&inspect.Input{Width: g.Width, Height: g.Height, ModelB: net == e.b, X: x, S: s, Mask: e.mask, P: r.Visible.Values})
	}
	if e.recurrent && (t == m2vsyntax.PictureI || t == m2vsyntax.PictureP) {
		// The values are rounded as the archive of the training data stores
		// them, so that a model trained on predictions written by
		// training/cmd/m2vcrun sees the same values here.
		e.values = grow(e.values, n)
		for i, v := range r.Visible.Values {
			e.values[i] = f16.Round(v)
		}
		e.tracker.SetValues(e.values)
	}
	return
}

// frameOf takes the frame f of the picture of g that the tracker just
// stepped, nil for none, if the Estimator has model B and the picture is
// displayed: it keeps a copy of it if the picture is a reference picture,
// the pictures predicted from it need it, and sets the model of r to model
// B if model B can run. It returns the frames of the anchors of the
// picture then, and leaves f in e.frame, which the caller clears.
func (e *Estimator) frameOf(r *Result, f *Frame, g *grid.Grid) (a1 *pixel.Frame, a2 *pixel.Frame) {
	if e.b == nil || f == nil || !r.Displayed {
		return
	}
	e.frame = f.pixelFrame()
	// The frame of a reference picture is kept whether or not the picture
	// is damaged. The frames of its anchors stay those before it.
	e.tracker.SetFrame(&e.frame)
	a1, a2 = e.tracker.Frames()
	if pixel.Ready(&e.frame, a1, a2, g.Width, g.Height) {
		r.Model, r.Threshold = ModelB, e.b.threshold
	}
	return
}

// Skip accounts for a picture that the decoder decodes but that the caller
// cannot pass to Estimate: one whose picture header cannot be parsed, or one
// for which Estimate returned an error. pts and dts are its time stamps in
// 90 kHz units, -1 if unknown. If it is or may be a reference picture, the
// Estimator takes it as the newer reference picture with damage everywhere,
// so that the pictures predicted from it are estimated as predicted from a
// broken picture.
//
// The two fields of a field picture make one frame and are passed once.
// Pictures the decoder never decodes, such as those in front of the first
// sequence header or those lost entirely, must not be passed at all: the
// Estimator notices lost reference pictures from the time stamps of the
// pictures after them, and Skip would end the rule that the leading B
// pictures at the start are not displayed.
func (e *Estimator) Skip(pts int64, dts int64, anchor Anchor) {
	e.tracker.Skip(pts, dts, state.Anchor(anchor))
	e.index++
}

// SkipFrame is Skip for a picture whose decoded frame f the caller has, nil
// if there is none. If the picture is or may be a reference picture and the
// Estimator has model B, it keeps a copy of f as the frame of that
// reference picture, so that model B can run for the pictures predicted
// from it. The size of the picture is not known, so f is not checked
// against it; a frame that does not fit the pictures that follow keeps
// model B from running for them. It never retains f.
func (e *Estimator) SkipFrame(pts int64, dts int64, anchor Anchor, f *Frame) {
	if e.b == nil || f == nil {
		e.Skip(pts, dts, anchor)
		return
	}
	e.frame = f.pixelFrame()
	e.tracker.SkipFrame(pts, dts, state.Anchor(anchor), &e.frame)
	e.frame = pixel.Frame{}
	e.index++
}

// Reset forgets the reference pictures, their frames included, and starts
// Result.Index from 0. Call it once at a discontinuity of the stream, before
// the first picture after it: after a splice, or after a part of the stream
// that the caller does not pass to Estimate or Skip because it cannot assess
// it. Until the next I picture, the pictures that follow are estimated as
// predicted from reference pictures of unknown content. A decoder keeps
// decoding after a discontinuity, so the pictures that follow are displayed,
// leading B pictures included; a new stream therefore takes a new Estimator
// (New), for which the leading B pictures of an open group of pictures at
// the start are not displayed.
func (e *Estimator) Reset() {
	e.tracker.Reset()
	e.auto.Reset()
	e.index = 0
}

// grow returns s with length n, reallocated if its capacity is smaller.
func grow[T any](s []T, n int) (out []T) {
	if cap(s) < n {
		s = make([]T, n)
	}
	out = s[:n]
	return
}

// flag returns 1 if set and 0 else.
func flag(set bool) (v float32) {
	if set {
		v = 1
	}
	return
}
