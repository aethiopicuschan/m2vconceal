package state

// Repair tells how the caller repaired the damage of a reference picture
// instead of leaving it to the decoder's concealment.
type Repair uint8

// The repairs that Tracker.Repair knows.
const (
	// RepairTrim is no repair: the damaged slices were cut out and the
	// decoder conceals what is missing. It changes nothing.
	RepairTrim Repair = iota
	// RepairFreeze replaced the picture by a copy of the reference picture
	// before it in decode order (the older one), so that the decoder holds
	// that content in its place.
	RepairFreeze
	// RepairCopy filled the lost macroblocks with unmoved copies of the
	// reference picture the picture is predicted from. For a P picture
	// that is what FFmpeg's concealment does, so it changes nothing.
	RepairCopy
	// RepairMove filled the lost macroblocks with copies of a reference
	// picture that follow the motion around them.
	RepairMove
)

// Repair changes the newer reference picture, which the last call of Step
// stored, to what the caller made of it, and reports whether it did. Like
// SetValues, it does nothing if the last call was not a Step that stored
// its picture, and it ends that: SetValues, SetFrame and Repair do nothing
// until the next Step.
//
//   - RepairFreeze: the picture takes the content of the older reference
//     picture (its damage, values, motion and frame) and keeps its time
//     stamps, and predictions from it are misreferenced, as from a
//     reference picture that was lost and whose place the older one
//     takes: the decoder shows the older picture where this one should
//     be. An unknown older picture leaves it unknown.
//   - RepairCopy: nothing changes (see RepairCopy).
//   - RepairMove: the values of its lost macroblocks become 0 for the
//     macroblocks predicted from them. They still differ from the
//     undamaged stream, so the damage reaches those as before, but they
//     carry no visible damage on. The concealment of a lost macroblock of
//     a later picture keeps the values from before (Output.PropValue of a
//     lost macroblock): FFmpeg conceals it with unmoved copies (a P
//     picture) or an unmoved average of both reference pictures (a B
//     picture), which shows moving content twice whether the reference
//     picture was repaired or not, and the models learned how that looks
//     only from the values of unrepaired reference pictures.
//
// An unknown repair changes nothing and reports false.
func (t *Tracker) Repair(r Repair) (ok bool) {
	if !t.stored || r > RepairMove {
		return
	}
	t.resolve()
	t.stored = false
	ok = true
	switch r {
	case RepairFreeze:
		older := &t.older
		t.newer = slot{
			known:    older.known,
			clean:    older.clean,
			wrong:    true,
			pts:      t.newer.pts,
			dts:      t.newer.dts,
			width:    older.width,
			height:   older.height,
			reach:    clone(older.reach),
			frac:     clone(older.frac),
			score:    clone(older.score),
			motion:   clone(older.motion),
			intra:    clone(older.intra),
			lost:     clone(older.lost),
			value:    clone(older.value),
			moved:    older.moved,
			source:   clone(older.source),
			frame:    t.newer.frame,
			deferred: older.deferred,
		}
		if older.hasFrame {
			t.newer.setFrame(older.frame)
		}
	case RepairMove:
		newer := &t.newer
		newer.moved = true
		newer.source = append(newer.source[:0], newer.value...)
		for i, lost := range t.newer.lost {
			if lost {
				t.newer.value[i] = 0
			}
		}
	}
	return
}
