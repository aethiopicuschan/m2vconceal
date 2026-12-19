package m2vconceal

import (
	"errors"
	"fmt"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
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
// it must see every picture of the stream in decode order, through Estimate
// or Skip.
//
// An Estimator is not safe for concurrent use. Estimators are independent of
// each other: streams can be estimated in parallel, one Estimator each.
type Estimator struct {
	// model runs the network.
	model *nn.Model
	// threshold is the operating point of the model.
	threshold float32
	// channels and scalars are the numbers of channels and scalars the
	// model takes, prefixes of those of the feature package.
	channels, scalars int
	// recurrent reports that the model takes the propagated values, which
	// the Estimator then sets from its own output.
	recurrent bool
	// auto computes the activity of the pictures.
	auto baseline.Auto
	// tracker follows the reference pictures.
	tracker *state.Tracker
	// index is Result.Index of the next picture.
	index int
	// slices, x, s, mask and values are buffers reused from picture to
	// picture: the slices for grid.Build, the channels and scalars of the
	// network, its mask, and the values of a reference picture.
	slices []grid.Slice
	x      []float32
	s      [feature.Scalars]float32
	mask   []bool
	values []float32
	// inspect, if not nil, receives the input of the network.
	inspect inspect.Func
}

// New returns an Estimator that has seen no picture. It uses the weights
// given with WithWeights, or else those embedded in the module, and returns
// an error that wraps ErrNoModel if there are none, or ErrInvalidWeights if
// they cannot be used.
func New(options ...Option) (e *Estimator, err error) {
	o := defaultOptions()
	for _, option := range options {
		if option != nil {
			option(&o)
		}
	}
	var w *nn.Weights
	if o.weights != nil {
		w, err = nn.Read(o.weights)
	} else {
		w, err = o.embedded()
	}
	if err != nil {
		return
	}
	h := &w.Header
	if err = compatible(h); err != nil {
		return
	}
	e = &Estimator{
		model:     nn.New(w, o.parallelism),
		threshold: float32(h.Threshold),
		channels:  h.Channels,
		scalars:   h.Scalars,
		recurrent: h.Channels == feature.Channels,
		tracker:   state.New(),
	}
	return
}

// labelThreshold is the threshold on the mean absolute luminance difference
// that defines what Result.Visible estimates.
const labelThreshold = 8

// compatible returns an error that wraps ErrInvalidWeights if a model with
// the header h does not estimate what Result.Visible documents or does not
// take the features of the feature package: it must be trained on the label
// threshold labelThreshold, made for the same feature schema, and take
// either all channels and scalars (recurrent) or all but the last of each.
func compatible(h *nn.Header) (err error) {
	var detail string
	switch {
	case h.LabelThreshold != labelThreshold:
		detail = fmt.Sprintf("model for the label threshold %v, want %d", h.LabelThreshold, labelThreshold)
	case h.FeatureSchema != feature.Schema:
		detail = fmt.Sprintf("model for feature schema %d, want %d", h.FeatureSchema, feature.Schema)
	case h.Channels == feature.Channels && h.Scalars == feature.Scalars,
		h.Channels == feature.Channels-1 && h.Scalars == feature.Scalars-1:
		return
	default:
		detail = fmt.Sprintf("model with %d input channels and %d scalars, want %d and %d, or %d and %d",
			h.Channels, h.Scalars, feature.Channels-1, feature.Scalars-1, feature.Channels, feature.Scalars)
	}
	err = errors.Join(ErrInvalidWeights, errors.New(detail))
	return
}

// Threshold returns the operating point of the model on Result.Visible,
// chosen in training: Visible.Mask(Threshold()) gives the macroblocks the
// model calls visibly broken.
func (e *Estimator) Threshold() (t float32) {
	t = e.threshold
	return
}

// Estimate takes the next picture in decode order and estimates how visibly
// broken its macroblocks are.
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
// Each call allocates the three maps of the Result and the per-macroblock
// state of the tracking, about 0.5 MB for a picture of 1080 lines.
func (e *Estimator) Estimate(p *Picture) (r Result, err error) {
	if err = p.check(); err != nil {
		return
	}
	e.slices = e.slices[:0]
	for _, s := range p.Slices {
		e.slices = append(e.slices, grid.Slice(s))
	}
	g, err := grid.Build(grid.Input{Syntax: p.Syntax, MBHeight: p.MBHeight, Slices: e.slices})
	// The buffer must not keep the caller's data alive.
	clear(e.slices)
	if err != nil {
		return
	}
	t := p.Syntax.CodingType
	score, activity, known := e.auto.Score(&g, t, p.PTS)
	o := e.tracker.Step(state.Picture{
		Grid:          &g,
		CodingType:    t,
		TopFieldFirst: p.TopFieldFirst,
		PTS:           p.PTS,
		DTS:           p.DTS,
		FramePeriod:   p.FramePeriod,
		Score:         score,
	})
	r = Result{
		Index:             e.index,
		CodingType:        t,
		TemporalReference: p.TemporalReference,
		PTS:               p.PTS,
		Displayed:         o.Displayed,
		Visible:           newMap(g.Width, g.Height),
		Lost:              newMap(g.Width, g.Height),
		Reach:             newMap(g.Width, g.Height),
	}
	e.index++
	n := g.Width * g.Height
	e.mask = grow(e.mask, n)
	damaged := false
	for i := range n {
		r.Lost.Values[i] = flag(o.Lost[i])
		r.Reach.Values[i] = flag(o.Reach[i])
		e.mask[i] = o.Lost[i] || o.Reach[i]
		damaged = damaged || e.mask[i]
	}
	if !o.Displayed || !damaged {
		return
	}
	e.x = grow(e.x, feature.Channels*n)
	if err = feature.Compute(&g, &o, feature.Picture{CodingType: t, Activity: activity, ActivityKnown: known}, e.x, e.s[:]); err != nil {
		return
	}
	if err = e.model.Forward(g.Height, g.Width, e.x[:e.channels*n], e.s[:e.scalars], e.mask, r.Visible.Values); err != nil {
		return
	}
	if e.inspect != nil {
		e.inspect(&inspect.Input{Width: g.Width, Height: g.Height, X: e.x, S: e.s[:], Mask: e.mask, P: r.Visible.Values})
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

// Reset forgets the reference pictures and starts Result.Index from 0. Call
// it once at a discontinuity of the stream, before the first picture after
// it: after a splice, or after a part of the stream that the caller does not
// pass to Estimate or Skip because it cannot assess it. Until the next I
// picture, the pictures that follow are estimated as predicted from
// reference pictures of unknown content. A decoder keeps decoding after a
// discontinuity, so the pictures that follow are displayed, leading B
// pictures included; a new stream therefore takes a new Estimator (New),
// for which the leading B pictures of an open group of pictures at the
// start are not displayed.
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
