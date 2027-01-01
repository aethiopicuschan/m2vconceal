package m2vconceal

import (
	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// Tracking reports whether damage that the Estimator knows of can reach the
// next picture: whether a reference picture that the next P or B picture
// may be predicted from is damaged anywhere, of unknown content (after New
// until the first reference picture, after Reset, or after Skip of a
// reference picture), or replaced (Repaired with RepairFreeze). While it
// reports false, an intact picture has no damage, and EstimateIntact does
// not parse it. A reference picture that was lost entirely (not passed at
// all) shows only in the time stamps of the pictures behind it, so even
// without Tracking, the next picture is damaged if such a picture was lost
// in front of it.
func (e *Estimator) Tracking() (ok bool) {
	ok = e.tracker.Tracking()
	return
}

// EstimateIntact is Estimate for a picture that the caller knows to be
// intact: all its slices are there, are intact and cover every macroblock,
// as in every picture of a stretch of the stream without losses. Its results
// are those of Estimate, but where the damage reaches nothing (the picture
// is not predicted from a damaged or wrong reference picture), it does not
// parse the slices: it only notes the time stamps and type of the picture
// and, for a reference picture, keeps a copy of its slices, which it parses
// only if a later picture has damage to conceal from it. Such a picture
// costs little more than the copy, and its Result is that of a picture
// without damage: maps without values (see Map), Model ModelA.
//
// Where the damage can reach the picture (Tracking, or a reference picture
// lost in front of it), EstimateIntact is Estimate. A caller that is not
// sure that a picture is intact passes it to Estimate: if a slice does not
// parse after all, Estimate counts its macroblocks as lost, while
// EstimateIntact may take them as intact.
//
// It takes no frame, so the reference pictures it takes without parsing
// them have none, and model B does not run for the pictures predicted from
// them; a caller of EstimateFrame passes intact pictures to EstimateFrame.
func (e *Estimator) EstimateIntact(p *Picture) (r Result, err error) {
	if err = p.check(); err != nil {
		return
	}
	in := grid.Input{Syntax: p.Syntax, MBHeight: p.MBHeight}
	if err = grid.Check(in); err != nil {
		return
	}
	t := p.Syntax.CodingType
	sp := state.Picture{
		CodingType:    t,
		TopFieldFirst: p.TopFieldFirst,
		PTS:           p.PTS,
		DTS:           p.DTS,
		FramePeriod:   p.FramePeriod,
	}
	width, height := p.Syntax.MBWidth, p.MBHeight
	if e.thorough || !e.tracker.QuietDeferred(sp, width, height) {
		r, err = e.estimate(p, nil)
		return
	}
	var d *state.Deferred
	if t == m2vsyntax.PictureI || t == m2vsyntax.PictureP {
		for _, s := range p.Slices {
			in.Slices = append(in.Slices, grid.Slice(s))
		}
		d = state.NewDeferred(in)
		e.auto.Defer(t, p.PTS, func() (activity int64, known bool) {
			var g grid.Grid
			// A picture that Check takes does not fail to build.
			_ = d.Build(&g)
			activity, known = baseline.Activity(&g, t, [2]int64{1, 1})
			return
		})
	}
	r = Result{
		Index:             e.index,
		CodingType:        t,
		TemporalReference: p.TemporalReference,
		PTS:               p.PTS,
		Displayed:         e.tracker.StepDeferred(sp, d),
		Visible:           Map{Width: width, Height: height},
		Lost:              Map{Width: width, Height: height},
		Reach:             Map{Width: width, Height: height},
		Model:             ModelA,
		Threshold:         e.a.threshold,
	}
	e.index++
	return
}
