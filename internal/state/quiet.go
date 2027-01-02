package state

import (
	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// quiet reports whether a picture predicted from the slot alone is
// undamaged: its damage is known and reaches none of its macroblocks, and
// the caller did not replace it (wrong).
func (s *slot) quiet() (ok bool) {
	ok = s.known && s.clean && !s.wrong
	return
}

// quietFor is quiet for a picture of the given size in macroblocks.
func (s *slot) quietFor(width int, height int) (ok bool) {
	ok = s.quiet() && s.usable(width, height)
	return
}

// dropsB reports that FFmpeg drops a B picture now: it has decoded no
// reference picture before the newer one since it started.
func (t *Tracker) dropsB() (ok bool) {
	ok = t.older.fresh && !t.older.known
	return
}

// Tracking reports whether damage that the Tracker knows of can reach the
// next picture: whether a reference picture that the next P or B picture
// may be predicted from is damaged anywhere, of unknown content (after New,
// Reset or Skip), or replaced (Repair with RepairFreeze). A reference
// picture that was lost entirely shows only in the time stamps of the
// pictures after it, so even without Tracking, the next picture is
// damaged if such a picture was lost in front of it.
func (t *Tracker) Tracking() (ok bool) {
	ok = !t.newer.quiet() || !t.older.quiet() && !t.dropsB()
	return
}

// Quiet reports whether the damage does not reach the picture at all, so
// that StepQuiet may take it in place of Step: it has no lost macroblock,
// and the reference pictures it may be predicted from are quiet, of its
// size and the right ones by the time stamps. Step would report no Reach,
// Frac, Max, Score or PropValue for it, and Misref would be false. A B
// picture that FFmpeg drops (see Output.Displayed) is quiet if it has no
// lost macroblock.
func (t *Tracker) Quiet(p Picture) (ok bool) {
	g := p.Grid
	ok = g.Intact == g.Width*g.Height && t.quiet(p, g.Width, g.Height)
	return
}

// quiet is Quiet for a picture of the given size in macroblocks that has no
// lost macroblock.
func (t *Tracker) quiet(p Picture, width int, height int) (ok bool) {
	switch p.CodingType {
	case m2vsyntax.PictureI:
		ok = true
	case m2vsyntax.PictureP:
		ok = t.newer.quietFor(width, height) && !t.misrefP(p, width, height)
	case m2vsyntax.PictureB:
		if t.dropsB() {
			ok = true
			return
		}
		ok = t.older.quietFor(width, height) && t.newer.quietFor(width, height) && t.misrefB(p, width, height) == [2]bool{}
	}
	return
}

// StepQuiet is Step for a picture for which Quiet reported true, without
// an Output: it reports only Output.Displayed, and leaves the Tracker as
// Step leaves it. The Output that Step would return has the Lost flags of
// the grid, all false, and zeros in the fields of the damage; only its
// fields of the concealment sources (Src*) are left out, which describe
// nothing to conceal.
func (t *Tracker) StepQuiet(p Picture) (displayed bool) {
	t.stored = false
	t.anchors = [2]*pixel.Frame{t.newer.frameOf(), t.older.frameOf()}
	if p.CodingType == m2vsyntax.PictureB && t.dropsB() {
		return
	}
	displayed = true
	if p.CodingType == m2vsyntax.PictureI || p.CodingType == m2vsyntax.PictureP {
		t.store(p, p.Grid.Width, p.Grid.Height, p.Grid.MBs, nil)
	}
	return
}

// Clone returns a copy of the Tracker that shares nothing with it, frames
// included: the two go on independently. The copy has no spare frame
// buffer, and Frames returns nil for it until its next Step.
func (t *Tracker) Clone() (c *Tracker) {
	c = &Tracker{older: t.older.clone(), newer: t.newer.clone(), stored: t.stored}
	return
}

// clone returns a copy of the slot that shares no buffer with it.
func (s *slot) clone() (c slot) {
	c = *s
	c.reach = clone(s.reach)
	c.frac = clone(s.frac)
	c.score = clone(s.score)
	c.motion = clone(s.motion)
	c.intra = clone(s.intra)
	c.lost = clone(s.lost)
	c.value = clone(s.value)
	c.source = clone(s.source)
	c.frame, c.hasFrame = nil, false
	if s.hasFrame {
		c.setFrame(s.frame)
	}
	return
}

// clone returns a copy of s, nil for nil.
func clone[T any](s []T) (c []T) {
	if s != nil {
		c = append(make([]T, 0, len(s)), s...)
	}
	return
}
