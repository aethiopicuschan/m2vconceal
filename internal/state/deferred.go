package state

import (
	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// Deferred is a picture that the caller vouches has no lost macroblock,
// whose slices are parsed only if the Tracker needs them: if it becomes a
// reference picture that the damage of a later picture is concealed from.
// It must not change once given to StepDeferred: the Tracker, its clones
// and the caller may share it.
type Deferred struct {
	// Input holds the picture, with slices that belong to the Deferred
	// alone (see NewDeferred).
	Input grid.Input
}

// NewDeferred returns a Deferred of the picture in, with copies of its
// slices, so that it does not keep the caller's data alive or see it
// change. The copies share one buffer.
func NewDeferred(in grid.Input) (d *Deferred) {
	size := 0
	for i := range in.Slices {
		size += len(in.Slices[i].Data)
	}
	data := make([]byte, 0, size)
	slices := make([]grid.Slice, len(in.Slices))
	for i, s := range in.Slices {
		start := len(data)
		data = append(data, s.Data...)
		slices[i] = grid.Slice{Row: s.Row, Data: data[start:len(data):len(data)], Intact: s.Intact}
	}
	d = &Deferred{Input: in}
	d.Input.Slices = slices
	return
}

// Build parses the slices of the Deferred into g (grid.BuildInto).
func (d *Deferred) Build(g *grid.Grid) (err error) {
	err = grid.BuildInto(g, d.Input)
	return
}

// QuietDeferred is Quiet for a picture of the given size in macroblocks
// that the caller vouches has no lost macroblock, without its grid.
func (t *Tracker) QuietDeferred(p Picture, width int, height int) (ok bool) {
	ok = t.quiet(p, width, height)
	return
}

// StepDeferred is StepQuiet for a picture d for which QuietDeferred reported
// true, without parsing it: p.Grid is not used. A reference picture keeps d
// to parse it when the Tracker needs what its macroblocks are (their motion,
// whether they are intra coded or lost), which is when a later picture has
// damage to conceal; until then the Tracker holds no more than d.
//
// If d does have lost macroblocks after all (a slice that does not parse),
// they count as lost where the picture conceals a later one, but not as
// damage that reaches the pictures predicted from it.
func (t *Tracker) StepDeferred(p Picture, d *Deferred) (displayed bool) {
	t.stored = false
	t.anchors = [2]*pixel.Frame{t.newer.frameOf(), t.older.frameOf()}
	if p.CodingType == m2vsyntax.PictureB && t.dropsB() {
		return
	}
	displayed = true
	if p.CodingType == m2vsyntax.PictureI || p.CodingType == m2vsyntax.PictureP {
		t.store(p, d.Input.Syntax.MBWidth, d.Input.MBHeight, nil, nil)
		t.newer.deferred = d
	}
	return
}

// resolve parses the deferred reference pictures and fills in what their
// macroblocks are.
func (t *Tracker) resolve() {
	for _, s := range []*slot{&t.older, &t.newer} {
		if s.deferred == nil {
			continue
		}
		// A slice that does not parse leaves its macroblocks lost; the
		// picture is not unsupported, or QuietDeferred would not have
		// been asked.
		_ = s.deferred.Build(&t.scratch)
		s.deferred = nil
		if len(t.scratch.MBs) != len(s.motion) {
			continue
		}
		for i := range t.scratch.MBs {
			mb := &t.scratch.MBs[i]
			s.motion[i] = motion(mb)
			s.intra[i] = mb.Intra
			s.lost[i] = mb.Lost
		}
	}
}
