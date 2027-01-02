// Package state follows the two reference pictures an MPEG-2 decoder holds
// and the damage it conceals, from picture to picture in decode order.
//
// For every picture it tells which macroblocks may differ from the undamaged
// stream (the reach of the damage), how much of what they are predicted from
// is damaged, and whether a reference picture the decoder uses is the wrong
// one or unknown. It also describes the reference pictures that the decoder
// conceals lost macroblocks from, and carries a value per macroblock of the
// reference pictures (such as the estimate of visible damage) along the
// predictions, as it carries the damage. The rules follow what FFmpeg's
// MPEG-2 decoder does with a stream whose damaged slices were cut out: it
// conceals what is missing, keeps its references across the gap, and
// predicts the following pictures from them.
//
// The Tracker also keeps a copy of the decoded frame of each reference
// picture, if the caller gives it one (SetFrame, SkipFrame), for the pixel
// features of internal/pixel: Frames returns the frames of the anchors of
// the last picture stepped.
package state

import (
	"math"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// UnknownScore is the baseline score of a macroblock that is predicted from a
// reference picture whose damage is unknown. It is the greatest score of
// baseline 3: the greatest activity, 64 half samples, over the whole picture.
const UnknownScore = 64

// MaxDistance is the greatest magnitude of Output.Distance. Greater
// distances, which come from long gaps or jumps of the time stamps, are
// reported as MaxDistance with their sign.
const MaxDistance = 127

// Anchor tells whether a picture the Tracker cannot describe is a reference
// picture (an I or a P picture).
type Anchor uint8

// The answers to whether a picture is a reference picture.
const (
	// AnchorUnknown means that it is not known. The picture is taken as a
	// reference picture, since a lost reference does more harm than a lost
	// B picture.
	AnchorUnknown Anchor = iota
	// AnchorYes means that it is a reference picture.
	AnchorYes
	// AnchorNo means that it is a B picture.
	AnchorNo
)

// Picture is a coded frame picture as the Tracker needs it.
type Picture struct {
	// Grid holds the macroblocks of the picture. It must not be nil.
	Grid *grid.Grid
	// CodingType is picture_coding_type.
	CodingType m2vsyntax.PictureCodingType
	// TopFieldFirst is top_field_first of the picture_coding_extension.
	TopFieldFirst bool
	// PTS is the presentation time stamp in 90 kHz units, or -1 if unknown.
	PTS int64
	// DTS is the decoding time stamp in 90 kHz units, or -1 if unknown.
	DTS int64
	// FramePeriod is the duration of a frame in 90 kHz units (3003 at 29.97
	// frames per second), or 0 if unknown.
	FramePeriod int64
	// Score is the baseline 3 score of the picture itself, as computed by
	// baseline.Auto. Its lost macroblocks carry it.
	Score float32
}

// Output is what the Tracker tells about a picture. Its slices have one
// value per macroblock, row by row, and belong to the caller.
type Output struct {
	// Displayed is false if FFmpeg outputs no frame for the picture: if no
	// macroblock of it is intact, or if it is a B picture in front of which
	// no reference picture was decoded since New.
	Displayed bool
	// Misref tells, by m2vsyntax.Forward and m2vsyntax.Backward, whether the
	// picture is predicted from a reference picture that is the wrong one,
	// because the right one was lost, or whose content is unknown.
	Misref [2]bool
	// Distance is the signed number of frames from the forward and the
	// backward reference picture to the picture, by presentation time:
	// positive for the forward one, negative for the backward one, 0 if
	// unknown or unused. It saturates at -MaxDistance and MaxDistance, so
	// that it fits in an int8.
	Distance [2]int
	// Lost is the Lost flag of the macroblocks of the grid.
	Lost []bool
	// Reach is baseline 1: the pixels of the macroblock can differ from
	// those of the undamaged stream.
	Reach []bool
	// Frac is baseline 2: the share of what the macroblock is predicted
	// from that is damaged, weighted by area; 1 for lost macroblocks.
	Frac []float32
	// Max is the greatest damage of the macroblocks it is predicted from; 1
	// for lost macroblocks.
	Max []float32
	// Score is baseline 3: the score of the picture on lost macroblocks, the
	// greatest score carried over from the macroblocks it is predicted from
	// on others the damage reaches, and 0 elsewhere.
	Score []float32
	// SrcMotion, SrcIntra, SrcLost and SrcDamage describe the macroblock at
	// the same position of the concealment sources of the picture: the
	// reference pictures that FFmpeg conceals a lost macroblock from. A P
	// picture copies the newer reference picture with zero motion, a B
	// picture averages the older and the newer one, and an I picture copies
	// the newer one unless it conceals spatially. Each is the mean over the
	// sources. SrcMotion is the motion of the source macroblock in pixels,
	// (|x|+|y|)/2 of its frame vectors (grid.FrameVectors) averaged over its
	// directions, 0 if it is intra coded or lost; SrcIntra and SrcLost are 1
	// if it is intra coded or lost; SrcDamage is 1 if the damage reaches it
	// (the Reach of the source). A source whose damage is unknown or whose
	// size differs counts as damage 1 and value 1, with motion, intra and
	// lost 0. They are filled for every picture, displayed or not.
	SrcMotion []float32
	SrcIntra  []float32
	SrcLost   []float32
	SrcDamage []float32
	// SrcUnknown reports that a concealment source is unknown or of another
	// size.
	SrcUnknown bool
	// PropValue carries the values of the reference pictures (see
	// Tracker.SetValues): on a lost macroblock, the mean over the
	// concealment sources of the value at the same position; on another
	// macroblock that the damage reaches, the area-weighted mean of the
	// values it is predicted from, exactly as Frac is that of the damage,
	// with 1 for a direction predicted from a wrong or unknown reference
	// picture; 0 elsewhere.
	PropValue []float32
}

// slot is a reference picture of the decoder.
type slot struct {
	// known reports that its damage is known. An unknown slot counts as
	// damaged everywhere.
	known bool
	// clean reports that the damage reaches none of its macroblocks and
	// that all its values are 0, so that a picture predicted from it
	// alone is undamaged (see Quiet).
	clean bool
	// wrong reports that its content is not what the stream coded for
	// it: the caller replaced the picture by a copy of the reference
	// picture before it (Repair with RepairFreeze). Predictions from it
	// are misreferenced, as from a reference picture that was lost.
	wrong bool
	// fresh reports that no reference picture was decoded into it since New.
	fresh bool
	// pts and dts are its time stamps, -1 if unknown.
	pts int64
	dts int64
	// width and height are its size in macroblocks if it is known.
	width  int
	height int
	// reach, frac and score are those of Output, for every macroblock.
	reach []bool
	frac  []float32
	score []float32
	// motion is the motion of every macroblock in pixels, as
	// Output.SrcMotion reports it.
	motion []float32
	// intra and lost are the Intra and Lost flags of every macroblock.
	intra []bool
	lost  []bool
	// value is the value of every macroblock: what SetValues set, or else
	// reach as 0 or 1.
	value []float32
	// moved reports that the caller filled its lost macroblocks with moved
	// copies (Repair with RepairMove), which zeroed their values. source
	// then holds the values from before: what the concealment of a lost
	// macroblock of a later picture takes at the same position. Its buffer
	// is reused while moved is false.
	moved  bool
	source []float32
	// frame is the buffer of the decoded frame of the picture, owned by
	// the slot and reused; nil until the slot first needs one. hasFrame
	// reports that it holds the frame of the picture.
	frame    *pixel.Frame
	hasFrame bool
	// deferred, if not nil, holds the slices of a picture that StepDeferred
	// stored without parsing them: motion, intra and lost are not filled in
	// yet (see resolve).
	deferred *Deferred
}

// usable reports whether the damage of the slot is known for a picture of
// the given size.
func (s *slot) usable(width int, height int) (ok bool) {
	ok = s.known && s.width == width && s.height == height
	return
}

// Tracker follows the reference pictures of a decoder. It is not safe for
// concurrent use.
type Tracker struct {
	// older and newer are the reference pictures the decoder holds, in
	// decode order: what a B picture is predicted from forward and backward,
	// and newer is what a P picture is predicted from.
	older slot
	newer slot
	// stored reports that the last call of Step made its picture the newer
	// reference picture, so that SetValues and SetFrame apply to it.
	stored bool
	// spare is a frame buffer that belongs to no slot, nil until the first
	// slot is dropped. A slot that is dropped leaves its buffer here and a
	// new slot takes the spare one, so that the frame of the dropped slot
	// stays intact until the next slot is made.
	spare *pixel.Frame
	// anchors holds the frames of the anchors A1 and A2 of the picture last
	// stepped (Frames), nil where there is none.
	anchors [2]*pixel.Frame
	// scratch receives the grids of deferred pictures (resolve).
	scratch grid.Grid
}

// New creates a Tracker that has not seen a reference picture yet.
func New() (t *Tracker) {
	t = &Tracker{}
	t.older = slot{fresh: true, pts: -1, dts: -1}
	t.newer = slot{fresh: true, pts: -1, dts: -1}
	return
}

// Reset forgets the reference pictures: both are unknown, and so damaged
// everywhere, until reference pictures are decoded again. The decoder still
// holds stale ones, so the pictures that follow are displayed.
//
// Output.Misref is set for a direction that is predicted from a reference
// picture that Reset made unknown: the next P picture, and the B pictures up
// to the second reference picture after Reset. Later pictures up to the next
// I picture are predicted from the right reference pictures, which were
// themselves predicted from unknown ones; they are not flagged, but the
// damage reaches them through Reach, Frac, Max and Score, except where the
// reference pictures since Reset are intra coded.
//
// The frames of the reference pictures are forgotten too.
func (t *Tracker) Reset() {
	t.older = slot{pts: -1, dts: -1, frame: t.older.frame}
	t.newer = slot{pts: -1, dts: -1, frame: t.newer.frame}
	t.stored = false
	t.anchors = [2]*pixel.Frame{}
}

// Skip accounts for a picture that the decoder decodes but the caller cannot
// describe. If it is or may be a reference picture, it takes the place of the
// newer reference picture as one whose damage is unknown, with the given time
// stamps (-1 if unknown).
//
// A picture that the decoder does not decode at all, such as one before the
// first sequence header, leaves the reference pictures as they are and must
// not be passed to Skip: Skip would end the leading B picture rule of Step,
// under which FFmpeg drops the B pictures in front of the first reference
// picture since New.
//
// The new reference picture has no frame; SkipFrame gives it one.
func (t *Tracker) Skip(pts int64, dts int64, anchor Anchor) {
	t.stored = false
	t.anchors = [2]*pixel.Frame{}
	if anchor == AnchorNo {
		return
	}
	dropped := t.older
	t.older = t.newer
	t.newer = slot{pts: pts, dts: dts, frame: t.take(&dropped)}
}

// SkipFrame is Skip followed by storing a copy of f, the decoded frame of
// the picture, as the frame of the new reference picture if the picture is
// or may be one. It reports whether it stored the frame: not for a B
// picture (AnchorNo) or a frame that is nil or not pixel.Frame.Valid. The
// size of the picture is unknown, so the frame is not checked against it.
// The Tracker never retains f.
func (t *Tracker) SkipFrame(pts int64, dts int64, anchor Anchor, f *pixel.Frame) (ok bool) {
	t.Skip(pts, dts, anchor)
	if anchor != AnchorNo {
		ok = t.newer.setFrame(f)
	}
	return
}

// take returns the spare frame buffer for a new slot and makes the buffer
// of the dropped slot the spare one.
func (t *Tracker) take(dropped *slot) (buffer *pixel.Frame) {
	buffer, t.spare = t.spare, dropped.frame
	return
}

// setFrame stores a copy of f in the slot and reports whether f is Valid.
func (s *slot) setFrame(f *pixel.Frame) (ok bool) {
	if !f.Valid() {
		return
	}
	if s.frame == nil {
		s.frame = &pixel.Frame{}
	}
	s.frame.CopyFrom(f)
	s.hasFrame = true
	ok = true
	return
}

// frameOf returns the frame of the slot, or nil if it has none.
func (s *slot) frameOf() (f *pixel.Frame) {
	if s.hasFrame {
		f = s.frame
	}
	return
}

// Frames returns the frames of the anchors A1 and A2 of the picture that
// the last call of Step took, as internal/pixel needs them: the newer and
// the older reference picture before the picture was stepped. For a B
// picture they are its backward and forward reference pictures, for a P
// picture A1 is its forward reference picture, for an I picture the
// previous reference picture. A frame is nil if its reference picture has
// none: if it was not given with SetFrame or SkipFrame, or Reset forgot it.
// Both are nil after Skip, SkipFrame and Reset.
//
// The frames belong to the Tracker. They stay unchanged until the next call
// of Step, Skip, SkipFrame or Reset, SetFrame included, and must not be
// changed.
func (t *Tracker) Frames() (a1 *pixel.Frame, a2 *pixel.Frame) {
	a1, a2 = t.anchors[0], t.anchors[1]
	return
}

// SetFrame stores a copy of f, the decoded frame of the reference picture
// that the last call of Step stored, and reports whether it did. Like
// SetValues, it does nothing if the last call was not a Step that stored
// its picture (a B picture, a picture without intact macroblocks, or a call
// of Skip or Reset since). It does nothing either if f does not fit the
// size of the picture (pixel.Frame.Fits). Call it for every reference
// picture the decoder outputs, damaged or not: the pictures predicted from
// it need its frame. The Tracker never retains f and reuses its buffers,
// so that storing frames of one size does not allocate once three reference
// pictures were stored.
func (t *Tracker) SetFrame(f *pixel.Frame) (ok bool) {
	if !t.stored || !f.Fits(t.newer.width, t.newer.height) {
		return
	}
	ok = t.newer.setFrame(f)
	return
}

// Step takes the next picture in decode order and returns what is known
// about it. An I or P picture that is displayed becomes the newer reference
// picture.
func (t *Tracker) Step(p Picture) (o Output) {
	t.resolve()
	g := p.Grid
	n := g.Width * g.Height
	o = Output{
		Lost:      make([]bool, n),
		Reach:     make([]bool, n),
		Frac:      make([]float32, n),
		Max:       make([]float32, n),
		Score:     make([]float32, n),
		SrcMotion: make([]float32, n),
		SrcIntra:  make([]float32, n),
		SrcLost:   make([]float32, n),
		SrcDamage: make([]float32, n),
		PropValue: make([]float32, n),
	}
	t.stored = false
	t.anchors = [2]*pixel.Frame{t.newer.frameOf(), t.older.frameOf()}
	for i := range g.MBs {
		o.Lost[i] = g.MBs[i].Lost
	}
	t.conceal(p, &o)
	if g.Intact == 0 {
		return
	}
	var refs [2]*slot
	switch p.CodingType {
	case m2vsyntax.PictureP:
		refs[m2vsyntax.Forward] = &t.newer
		o.Misref[m2vsyntax.Forward] = t.misrefP(p, g.Width, g.Height)
	case m2vsyntax.PictureB:
		if t.older.fresh && !t.older.known {
			// FFmpeg drops a B picture if it has decoded no reference
			// picture before the newer one since it started.
			return
		}
		refs = [2]*slot{&t.older, &t.newer}
		o.Misref = t.misrefB(p, g.Width, g.Height)
	}
	o.Displayed = true
	for s, ref := range refs {
		if ref != nil {
			o.Distance[s] = distance(p.PTS, ref.pts, p.FramePeriod)
		}
	}
	var cells []cell
	for row := range g.Height {
		for column := range g.Width {
			i := row*g.Width + column
			mb := &g.MBs[i]
			var e effect
			switch {
			case mb.Lost:
				e = effect{reach: true, frac: 1, max: 1, score: p.Score, value: o.PropValue[i]}
			case mb.Intra:
			default:
				e, cells = predicted(mb, column, row, g.Width, g.Height, refs, o.Misref, cells)
			}
			if !e.reach {
				e.value = 0
			}
			o.Reach[i], o.Frac[i], o.Max[i], o.Score[i], o.PropValue[i] = e.reach, e.frac, e.max, e.score, e.value
		}
	}
	if p.CodingType == m2vsyntax.PictureI || p.CodingType == m2vsyntax.PictureP {
		t.store(p, g.Width, g.Height, g.MBs, &o)
	}
	return
}

// SetValues sets the values of the reference picture that the last call of
// Step stored, one per macroblock, row by row, and reports whether it did.
// It does nothing if the last call was not a Step that stored its picture
// (a B picture, a picture without intact macroblocks, or a call of Skip or
// Reset since), or if the number of values differs from that of the
// macroblocks. Until it is called, the values of a reference picture are
// its Reach as 0 or 1. Output.PropValue carries the values on to the
// pictures predicted from it.
func (t *Tracker) SetValues(values []float32) (ok bool) {
	if !t.stored || len(values) != len(t.newer.value) {
		return
	}
	copy(t.newer.value, values)
	for _, v := range values {
		if v != 0 {
			t.newer.clean = false
			break
		}
	}
	ok = true
	return
}

// conceal fills the fields of o that describe the concealment sources of
// the picture, and PropValue of its lost macroblocks.
func (t *Tracker) conceal(p Picture, o *Output) {
	g := p.Grid
	sources := [2]*slot{&t.newer}
	count := Sources(p.CodingType)
	if count == 2 {
		sources = [2]*slot{&t.older, &t.newer}
	}
	for _, s := range sources[:count] {
		usable := s.usable(g.Width, g.Height)
		value := s.value
		if s.moved {
			value = s.source
		}
		o.SrcUnknown = o.SrcUnknown || !usable
		for i := range o.SrcDamage {
			if !usable {
				o.SrcDamage[i]++
				o.PropValue[i]++
				continue
			}
			o.SrcMotion[i] += s.motion[i]
			o.SrcIntra[i] += flag(s.intra[i])
			o.SrcLost[i] += flag(s.lost[i])
			o.SrcDamage[i] += flag(s.reach[i])
			o.PropValue[i] += value[i]
		}
	}
	n := float32(count)
	for i := range o.SrcDamage {
		o.SrcMotion[i] /= n
		o.SrcIntra[i] /= n
		o.SrcLost[i] /= n
		o.SrcDamage[i] /= n
		o.PropValue[i] /= n
		if !o.Lost[i] {
			o.PropValue[i] = 0
		}
	}
}

// Sources returns the number of concealment sources of a picture of the
// given picture_coding_type: 2 for a B picture (the older and the newer
// reference picture), 1 else (the newer one).
func Sources(t m2vsyntax.PictureCodingType) (n int) {
	n = 1
	if t == m2vsyntax.PictureB {
		n = 2
	}
	return
}

// flag returns 1 if set and 0 else.
func flag(set bool) (v float32) {
	if set {
		v = 1
	}
	return
}

// motion returns the motion of a macroblock in pixels: (|x|+|y|)/2 of its
// frame vectors, averaged over its directions of prediction; 0 for intra
// coded and lost macroblocks. The vectors count half samples, so a direction
// moves by (|X|+|Y|)/4 pixels.
func motion(mb *grid.MB) (m float32) {
	mv, _ := grid.FrameVectors(mb)
	sum, used := 0, 0
	for s, on := range [2]bool{mb.Forward, mb.Backward} {
		if on {
			sum += abs(int(mv[2*s])) + abs(int(mv[2*s+1]))
			used++
		}
	}
	if used > 0 && !mb.Intra && !mb.Lost {
		m = float32(sum) / float32(4*used)
	}
	return
}

// abs returns the magnitude of v.
func abs(v int) (m int) {
	m = max(v, -v)
	return
}

// misrefP returns whether a P picture is predicted from the wrong reference
// picture. The decoding time stamp of a reference picture of a stream with
// B pictures is the presentation time stamp of the reference picture
// before it.
func (t *Tracker) misrefP(p Picture, width int, height int) (wrong bool) {
	wrong = !t.newer.usable(width, height) || t.newer.wrong || reordered(p.PTS, p.DTS) && differ(p.DTS, t.newer.pts)
	return
}

// misrefB returns whether a B picture is predicted from the wrong reference
// pictures, by m2vsyntax.Forward and m2vsyntax.Backward.
//
// A B picture lies between the two reference pictures the decoder holds. If
// it is presented after the newer one, the reference picture that should
// follow it was lost, and both references are wrong. The backward reference
// is wrong as well if the B picture is presented before the newer reference
// picture was decoded. The forward reference is wrong if it is not the
// reference picture before the newer one, which the decoding time stamp of
// the newer one tells, or if the B picture is presented before it.
//
// Worked example, in decode order: I2 B0 B1 [P5 lost] B3 B4 P8 B6 B7. B3 and
// B4 are presented after I2, the newer reference picture, so both their
// references are wrong. P8 is decoded at 5, which is not the presentation
// time of I2, so it is predicted from the wrong reference picture. B6 and B7
// lie between I2 and P8, but P8 was decoded at 5 and not at 2, so their
// forward reference is wrong; their backward one, P8, is right.
func (t *Tracker) misrefB(p Picture, width int, height int) (wrong [2]bool) {
	older, newer := &t.older, &t.newer
	after := notBefore(p.PTS, newer.pts)
	wrong[m2vsyntax.Backward] = !newer.usable(width, height) || newer.wrong || after || notAfter(p.PTS, newer.dts)
	wrong[m2vsyntax.Forward] = !older.usable(width, height) || older.wrong || after ||
		reordered(newer.pts, newer.dts) && differ(newer.dts, older.pts) || notAfter(p.PTS, older.pts)
	return
}

// store makes the picture the newer reference picture, reusing the buffers of
// the older one that is dropped, except for its frame (see Tracker.spare).
// Its values are its reach as 0 or 1 until SetValues sets them, and it has
// no frame until SetFrame. width and height are its size in macroblocks,
// mbs its macroblocks (none for a deferred picture, whose motion, intra
// and lost stay 0 until resolve), and o its output, or nil for a quiet
// picture (StepQuiet, StepDeferred), which the damage does not reach at
// all.
func (t *Tracker) store(p Picture, width int, height int, mbs []grid.MB, o *Output) {
	dropped := t.older
	t.older = t.newer
	n := width * height
	s := slot{
		known:  true,
		clean:  true,
		pts:    p.PTS,
		dts:    p.DTS,
		width:  width,
		height: height,
		reach:  resize(dropped.reach, n),
		frac:   resize(dropped.frac, n),
		score:  resize(dropped.score, n),
		motion: resize(dropped.motion, n),
		intra:  resize(dropped.intra, n),
		lost:   resize(dropped.lost, n),
		value:  resize(dropped.value, n),
		source: dropped.source,
		frame:  t.take(&dropped),
	}
	if o != nil {
		copy(s.reach, o.Reach)
		copy(s.frac, o.Frac)
		copy(s.score, o.Score)
	}
	for i := range mbs {
		s.motion[i] = motion(&mbs[i])
		s.intra[i] = mbs[i].Intra
		s.lost[i] = mbs[i].Lost
	}
	for i := range n {
		s.value[i] = flag(s.reach[i])
		s.clean = s.clean && !s.reach[i]
	}
	t.newer = s
	t.stored = true
}

// resize returns s with length n and all elements zero, reallocated if its
// capacity is smaller.
func resize[T any](s []T, n int) (out []T) {
	if cap(s) < n {
		s = make([]T, n)
	}
	out = s[:n]
	clear(out)
	return
}

// effect is what the damage of the reference pictures does to a macroblock.
type effect struct {
	// reach reports that the damage reaches the macroblock.
	reach bool
	// frac is the area-weighted share of damage it is predicted from.
	frac float32
	// max is the greatest damage it is predicted from.
	max float32
	// score is the greatest baseline 3 score carried over to it.
	score float32
	// value is the area-weighted mean of the values it is predicted from.
	value float32
}

// add merges the effect of another direction or field into e. The caller
// averages frac and value.
func (e *effect) add(o effect) {
	e.reach = e.reach || o.reach
	e.frac += o.frac
	e.value += o.value
	e.max = max(e.max, o.max)
	e.score = max(e.score, o.score)
}

// unknown is the effect of a reference picture that is wrong or unknown.
var unknown = effect{reach: true, frac: 1, max: 1, score: UnknownScore, value: 1}

// predicted returns the effect on a macroblock that is predicted from the
// reference pictures. cells is a buffer to reuse; it is returned.
func predicted(mb *grid.MB, column int, row int, width int, height int, refs [2]*slot, misref [2]bool, cells []cell) (e effect, out []cell) {
	out = cells
	used := 0
	for s, on := range [2]bool{mb.Forward, mb.Backward} {
		if !on {
			continue
		}
		used++
		ref := refs[s]
		if ref == nil || misref[s] {
			e.add(unknown)
			continue
		}
		var d effect
		halves := halvesOf(mb)
		for half := range halves {
			out = footprint(out[:0], mb, column, row, s, half, width, height)
			d.add(ref.effect(out))
		}
		d.frac /= float32(halves)
		d.value /= float32(halves)
		e.add(d)
	}
	if used > 0 {
		e.frac /= float32(used)
		e.value /= float32(used)
	}
	return
}

// effect returns the damage of the slot within a footprint.
func (s *slot) effect(cells []cell) (e effect) {
	frac, value := 0.0, 0.0
	for _, c := range cells {
		frac += c.weight * float64(s.frac[c.index])
		value += c.weight * float64(s.value[c.index])
		e.max = max(e.max, s.frac[c.index])
		if s.reach[c.index] {
			e.reach = true
			e.score = max(e.score, s.score[c.index])
		}
	}
	e.frac = float32(frac)
	e.value = float32(value)
	return
}

// cell is a macroblock of a reference picture that a prediction reads, with
// the share of the samples read from it.
type cell struct {
	// index is the macroblock, row*width+column.
	index int
	// weight is the share of the samples read from it.
	weight float64
}

// halvesOf returns the number of footprints of a prediction: 2 for field and
// dual prime prediction, one for each field of the macroblock, and 1 else.
func halvesOf(mb *grid.MB) (n int) {
	n = 1
	if mb.Prediction == m2vsyntax.FieldPrediction || mb.Prediction == m2vsyntax.DualPrime {
		n = 2
	}
	return
}

// span counts the macroblocks that a run of samples covers.
type span struct {
	// first is the macroblock of the first sample.
	first int
	// counts holds the number of samples in first and the macroblocks
	// after it.
	counts [3]int
	// total is the number of samples.
	total int
}

// add counts a sample in macroblock m. Samples come in ascending order and
// cover at most three macroblocks.
func (s *span) add(m int) {
	if s.total == 0 {
		s.first = m
	}
	s.counts[m-s.first]++
	s.total++
}

// footprint appends to cells the macroblocks of the reference picture that
// the luminance prediction of direction s of the macroblock at column and row
// reads, in a picture of width by height macroblocks, with their weights. For
// field and dual prime prediction, half selects the field of the macroblock
// (0 top, 1 bottom).
//
// A frame vector (X, Y) in half samples reads the samples x0 = 16c+(X>>1) to
// x0+15+(X&1) and the lines y0 = 16r+(Y>>1) to y0+15+(Y&1): a half sample
// position reads one sample more. A field vector (X, Yf) with field select FS
// reads the field lines fl0 = 8r+(Yf>>1) to fl0+7+(Yf&1) of the field FS,
// which are the frame lines 2fl+FS. Samples outside the picture are clamped
// to its edge, as FFmpeg's edge emulation does. (The lines 2fl and 2fl+1 lie
// in the same macroblock row, so FS never changes the footprint; it is kept
// to follow the rule as stated.)
//
// Dual prime prediction (which the broadcasts in question do not use) is
// approximated by a field prediction of each field from the field of the same
// parity with the transmitted vector Vectors[0][s]; the prediction from the
// opposite parity, with its derived vector, is left out.
func footprint(cells []cell, mb *grid.MB, column int, row int, s int, half int, width int, height int) (out []cell) {
	v, fs := mb.Vectors[half][s], int(mb.FieldSelect[half][s])
	if mb.Prediction == m2vsyntax.DualPrime {
		v, fs = mb.Vectors[0][s], half
	}
	var columns, rows span
	x0 := 16*column + int(v.X>>1)
	for x := x0; x <= x0+15+int(v.X&1); x++ {
		columns.add(min(max(x, 0), 16*width-1) >> 4)
	}
	switch mb.Prediction {
	case m2vsyntax.FieldPrediction, m2vsyntax.DualPrime:
		fl0 := 8*row + int(v.Y>>1)
		for fl := fl0; fl <= fl0+7+int(v.Y&1); fl++ {
			rows.add((2*min(max(fl, 0), 8*height-1) + fs) >> 4)
		}
	default:
		y0 := 16*row + int(v.Y>>1)
		for y := y0; y <= y0+15+int(v.Y&1); y++ {
			rows.add(min(max(y, 0), 16*height-1) >> 4)
		}
	}
	out = cells
	total := float64(columns.total * rows.total)
	for i, nr := range rows.counts {
		for j, nc := range columns.counts {
			if nr > 0 && nc > 0 {
				out = append(out, cell{index: (rows.first+i)*width + columns.first + j, weight: float64(nr*nc) / total})
			}
		}
	}
	return
}

// timestampModulo is the wrap-around point of a 33-bit time stamp.
const timestampModulo = int64(1) << 33

// sub returns a-b, wrapped on 33 bits into -2^32 to 2^32-1.
func sub(a int64, b int64) (d int64) {
	d = (a - b) & (timestampModulo - 1)
	if d >= timestampModulo/2 {
		d -= timestampModulo
	}
	return
}

// known reports whether time stamps are known.
func known(ts ...int64) (ok bool) {
	ok = true
	for _, t := range ts {
		ok = ok && t >= 0
	}
	return
}

// notBefore reports a >= b, wrap-aware; false if either is unknown.
func notBefore(a int64, b int64) (ok bool) {
	ok = known(a, b) && sub(a, b) >= 0
	return
}

// notAfter reports a <= b, wrap-aware; false if either is unknown.
func notAfter(a int64, b int64) (ok bool) {
	ok = known(a, b) && sub(a, b) <= 0
	return
}

// differ reports a != b, wrap-aware; false if either is unknown.
func differ(a int64, b int64) (ok bool) {
	ok = known(a, b) && sub(a, b) != 0
	return
}

// reordered reports that a reference picture is decoded before it is
// presented, as in every stream with B pictures. Only then is its decoding
// time stamp the presentation time stamp of the reference picture before
// it. A stream without B pictures (low delay) has equal time stamps, or no
// DTS at all.
func reordered(pts int64, dts int64) (ok bool) {
	ok = differ(pts, dts)
	return
}

// distance returns the number of frames from ref to pts, rounded and
// saturated at -MaxDistance and MaxDistance, or 0 if anything is unknown.
func distance(pts int64, ref int64, period int64) (frames int) {
	if !known(pts, ref) || period <= 0 {
		return
	}
	frames = int(math.Round(float64(sub(pts, ref)) / float64(period)))
	frames = min(max(frames, -MaxDistance), MaxDistance)
	return
}
