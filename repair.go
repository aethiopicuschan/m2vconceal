package m2vconceal

import (
	"errors"
	"fmt"

	"github.com/aethiopicuschan/m2vconceal/internal/baseline"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// Repair tells Repaired how the caller repaired a damaged reference picture
// (an I or a P picture) instead of leaving its lost macroblocks to the
// decoder's concealment, as the Estimator assumes by default.
type Repair uint8

// The repairs that Repaired knows. They have the values of internal/state.
const (
	// RepairTrim is no repair: the damaged slices were cut out and the
	// decoder conceals what is missing. Repaired changes nothing.
	RepairTrim Repair = iota
	// RepairFreeze replaced the picture by a copy of the reference picture
	// in front of it in decode order, which the decoder then holds in its
	// place (tsfixer's freeze).
	RepairFreeze
	// RepairCopy filled the lost macroblocks with unmoved copies of the
	// reference picture that the picture is predicted from (tsfixer's
	// slice repair). For a P picture that is what FFmpeg's concealment
	// does, so Repaired changes nothing.
	RepairCopy
	// RepairMove filled the lost macroblocks with copies of a reference
	// picture that follow the motion around them (tsfixer's motion vector
	// repair).
	RepairMove
)

// String returns the name of the repair.
func (r Repair) String() (s string) {
	switch r {
	case RepairTrim:
		s = "trim"
	case RepairFreeze:
		s = "freeze"
	case RepairCopy:
		s = "copy"
	case RepairMove:
		s = "move"
	default:
		s = fmt.Sprintf("Repair(%d)", uint8(r))
	}
	return
}

// Repaired tells the Estimator that the caller repaired the reference
// picture that the last call took (Estimate, EstimateFrame or
// EstimateIntact) otherwise
// than by trimming it, so that the pictures predicted from it are estimated
// as predicted from the repaired picture. It changes nothing about the
// result of that picture itself. It returns an error that wraps ErrRepair,
// and changes nothing, if the last call that stepped the Estimator did not
// make its picture a reference picture (a B picture, a picture that is not
// displayed, or a call of Skip, SkipFrame or Reset), if
// Repaired was called for it already, or if r is unknown.
//
// The model learned only what FFmpeg's concealment of trimmed pictures looks
// like, so the Estimator can follow a repair only as far as the tracking of
// the damage goes:
//
//   - RepairFreeze: the picture takes the content of the reference picture
//     in front of it in decode order, with its damage and its frame, and
//     the pictures predicted from it are estimated as predicted from the
//     wrong reference picture, exactly as if the picture had been lost
//     entirely and the decoder had kept the one in front of it: the damage
//     reaches all of their macroblocks that are not intra coded. This is
//     what a decoder shows if the pictures behind a frozen one are not
//     replaced as well; a caller that replaces them up to the next intact I
//     picture, as tsfixer's freeze does, may ignore their estimates. Their
//     own lost macroblocks are concealed from the frozen content, with its
//     values, as after the loss of a whole reference picture; most are
//     estimated more visible than after trimming, but some less.
//   - RepairCopy: nothing changes (see RepairCopy).
//   - RepairMove: the damage still reaches what is predicted from the lost
//     macroblocks, which differ from the undamaged stream, but the
//     estimates of visible damage that the Estimator carries on from them
//     to the macroblocks predicted from them (see Recurrent) become 0: the
//     Estimator takes the caller's word that the moved copies hide the
//     damage. The lost macroblocks of the pictures behind it keep the
//     estimates from before the repair, as after trimming: FFmpeg conceals
//     them with unmoved copies (a P picture) or an unmoved average of both
//     reference pictures (a B picture), which shows moving content twice
//     whatever the reference picture holds there, and the model learned
//     how that looks only from unrepaired reference pictures (up to
//     v0.2.0, they took the values 0 as well, and a B picture that lost
//     most of its macroblocks behind a moved picture was estimated to show
//     no visible damage). The lower values still reach the reference
//     pictures predicted from the repaired one, and from these a lost
//     macroblock takes its values, so a B picture between them may be
//     estimated lower than after trimming: on four recordings with light
//     damage, moving every damaged reference picture left 5 of 1050
//     damaged B pictures without a visible macroblock that had 1 to 16
//     after trimming. This only has an effect with a recurrent model, as
//     the embedded ones are.
//
// A caller that decides how to repair a picture only after estimating the
// pictures behind it saves a Checkpoint right after the picture (Save),
// estimates the pictures behind it, and then restores the checkpoint,
// calls Repaired and estimates those pictures again (see Restore).
func (e *Estimator) Repaired(r Repair) (err error) {
	if r > RepairMove {
		err = errors.Join(ErrRepair, fmt.Errorf("unknown repair %d", uint8(r)))
		return
	}
	if !e.tracker.Repair(state.Repair(r)) {
		err = errors.Join(ErrRepair, fmt.Errorf("%v of a picture that is no new reference picture", r))
	}
	return
}

// Checkpoint is the state of an Estimator at one point of its stream: what
// it knows of the reference pictures, the frames of model B included, and
// the index of the next picture. Save makes one and Restore goes back to
// it, as often as needed.
type Checkpoint struct {
	// owner is the Estimator that saved it.
	owner *Estimator
	// tracker, auto and index are the state of owner.
	tracker *state.Tracker
	auto    baseline.Auto
	index   int
}

// Save returns a Checkpoint of the current state of the Estimator. It
// copies what the Estimator holds of its two reference pictures: about
// 0.25 MB for pictures of 1080 lines, and with model B their frames, about
// 2.3 MB each.
func (e *Estimator) Save() (c *Checkpoint) {
	c = &Checkpoint{owner: e, tracker: e.tracker.Clone(), auto: e.auto, index: e.index}
	return
}

// Restore returns the Estimator to the state of c, which Save of the same
// Estimator returned: the pictures since are forgotten, and the next
// picture gets the Index it would have got after the checkpoint. If the
// checkpoint was saved right after a reference picture, Repaired applies to
// that picture again. It returns an error that wraps ErrCheckpoint, and
// changes nothing, if c is nil or was saved by another Estimator.
//
// A caller that looks ahead before it settles a picture (see Repaired)
// restores the checkpoint of the picture, applies its decision and passes
// the pictures behind it again, with the same calls, to get their
// estimates under that decision.
func (e *Estimator) Restore(c *Checkpoint) (err error) {
	switch {
	case c == nil:
		err = errors.Join(ErrCheckpoint, errors.New("nil checkpoint"))
		return
	case c.owner != e:
		err = errors.Join(ErrCheckpoint, errors.New("checkpoint saved by another estimator"))
		return
	}
	e.tracker = c.tracker.Clone()
	e.auto = c.auto
	e.index = c.index
	return
}
