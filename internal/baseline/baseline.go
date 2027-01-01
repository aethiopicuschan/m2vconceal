// Package baseline holds the rule of tsfixer's Auto fixer as a baseline score
// of how visible the damage of a picture is.
//
// tsfixer (github.com/aethiopicuschan/tsfixer, v0.0.4, commit 640f844)
// decides for every damaged I or P picture whether to repair its missing rows
// or to freeze the video up to the next I picture. It freezes if the mean
// motion of the intact rows (its activity), in half samples, times the share
// of rows that are missing exceeds 8, or if the motion is unknown. That
// product is the score of baseline 3. The line numbers below refer to
// pkg/fixer/video of that commit.
// The rule is the same in v0.0.6 (commit a8c1959), whose trim mode builds
// the training data; only the line numbers of freeze.go moved there.
//
// The score is continuous here and applied to B pictures as well, which
// tsfixer never freezes (it chooses between unmoved and moved copies for
// them, auto.go:109-113). tsfixer tuned its limit for a different target: a
// mean squared error of up to 80 after its own motion vector repair of the
// P picture and the pictures up to the next I picture (auto.go:27-36), not
// the visibility of FFmpeg's concealment.
package baseline

import (
	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

const (
	// MotionUnit is the number of units of motion in a half sample
	// (motionUnit, motion.go:14).
	MotionUnit = 16
	// ActivityLimit caps the motion of a single macroblock, in units of
	// motion, and is what an intra coded macroblock counts
	// (activityLimit, auto.go:14).
	ActivityLimit = 64 * MotionUnit
	// RepairLimit is the score above which tsfixer's Auto fixer freezes an I
	// or P picture instead of repairing it: activityRepair (auto.go:18) in
	// half samples, compared at auto.go:115.
	RepairLimit = 8
	// UnknownScore is the score of a picture whose motion is unknown, per
	// share of lost rows: the greatest activity in half samples. tsfixer
	// always freezes such a picture (auto.go:115, freeze.go:460-462).
	UnknownScore = ActivityLimit / MotionUnit
)

// timestampModulo is the wrap-around point of a 33-bit time stamp.
const timestampModulo = int64(1) << 33

// Auto computes the baseline 3 score of pictures in decode order. It follows
// the reference pictures the way tsfixer's freezeStrategy does, as far as the
// score depends on them. The zero value is ready to use. It is not safe for
// concurrent use.
type Auto struct {
	// anchors is the number of reference pictures seen, up to 2
	// (freezeStrategy.anchors, freeze.go:154-155, counted at freeze.go:407).
	anchors int
	// forward and backward are the presentation times of the two latest
	// reference pictures in decode order (freeze.go:156-159, set at
	// freeze.go:405).
	forward  int64
	backward int64
	// flow is the activity of the latest reference picture if that is a P
	// picture, and flowKnown reports that it is known. It stands in for the
	// motion of an I picture (freezeStrategy.flow, freeze.go:175-178, set at
	// freeze.go:339 and 344, cleared by every reference picture at
	// freeze.go:410).
	flow      int64
	flowKnown bool
	// hasFlow reports that the latest reference picture is a P picture, so
	// that flow and flowKnown are meaningful.
	hasFlow bool
	// deferred, if not nil, computes flow and flowKnown, which Defer left
	// open.
	deferred func() (activity int64, known bool)
}

// Reset forgets the reference pictures, as freezeStrategy.reset does
// (freeze.go:194-200).
func (a *Auto) Reset() {
	*a = Auto{}
}

// Score returns the baseline 3 score of a picture with the given grid,
// picture_coding_type and presentation time stamp (90 kHz, -1 if unknown),
// and records it if it is a reference picture with at least one intact
// macroblock.
//
// activity is the mean motion of the macroblocks of the rows without lost
// macroblocks in units of 1/16 half sample, normalised to the distance
// between two reference pictures (motionField.activity, auto.go:121-142).
// I pictures have none and take that of the P picture in front of them
// (freeze.go:454-455). known is false if there is no such row, or for an I
// picture, no such P picture.
//
// score is activity in half samples times the share of rows with lost
// macroblocks, or UnknownScore times that share if the activity is unknown.
// tsfixer freezes an I or P picture whose score exceeds RepairLimit
// (auto.go:115).
func (a *Auto) Score(g *grid.Grid, t m2vsyntax.PictureCodingType, pts int64) (score float32, activity int64, known bool) {
	if t == m2vsyntax.PictureI {
		if a.hasFlow {
			a.resolve()
			activity, known = a.flow, a.flowKnown
		}
	} else {
		activity, known = Activity(g, t, a.references(pts))
	}
	share := 0.0
	if g.Height > 0 {
		share = float64(g.LostRows) / float64(g.Height)
	}
	if known {
		score = float32(float64(activity) / MotionUnit * share)
	} else {
		score = float32(UnknownScore * share)
	}
	if g.Intact > 0 && (t == m2vsyntax.PictureI || t == m2vsyntax.PictureP) {
		a.anchor(pts)
		a.hasFlow = t == m2vsyntax.PictureP
		if a.hasFlow {
			a.flow, a.flowKnown = activity, known
		}
	}
	return
}

// anchor records a reference picture (freezeStrategy.anchor,
// freeze.go:404-411).
func (a *Auto) anchor(pts int64) {
	a.forward, a.backward = a.backward, pts
	a.anchors = min(a.anchors+1, 2)
	a.hasFlow, a.flow, a.flowKnown, a.deferred = false, 0, false, nil
}

// Defer records a reference picture without lost macroblocks, of the given
// picture_coding_type and presentation time stamp, as Score records it, but
// without its grid: flow, for a P picture, computes its activity when an I
// picture needs it, which Score would have returned for it. flow is called
// at most once per copy of the Auto and must not depend on anything that
// changes.
func (a *Auto) Defer(t m2vsyntax.PictureCodingType, pts int64, flow func() (activity int64, known bool)) {
	if t != m2vsyntax.PictureI && t != m2vsyntax.PictureP {
		return
	}
	a.anchor(pts)
	if a.hasFlow = t == m2vsyntax.PictureP; a.hasFlow {
		a.deferred = flow
	}
}

// resolve computes the activity that Defer left open.
func (a *Auto) resolve() {
	if a.deferred != nil {
		a.flow, a.flowKnown = a.deferred()
		a.deferred = nil
	}
}

// references returns the distances of a B picture presented at pts from the
// two reference pictures, in 90 kHz units, or {1, 1} if they are not known
// (freezeStrategy.referencesOf, motion.go:58-70).
func (a *Auto) references(pts int64) (distances [2]int64) {
	distances = [2]int64{1, 1}
	if a.anchors < 2 || pts < 0 || a.forward < 0 || a.backward < 0 {
		return
	}
	if before, after := sub(pts, a.forward), sub(a.backward, pts); before > 0 && after > 0 {
		distances = [2]int64{before, after}
	}
	return
}

// Activity returns the mean motion of the macroblocks of the rows of g
// without lost macroblocks, in units of motion, as motionField.activity does
// (auto.go:121-142): each macroblock counts the L1 norm of its motion, capped
// at ActivityLimit, and an intra coded one counts ActivityLimit. distances
// are those of a B picture from its reference pictures (see Motion). known is
// false if every row has a lost macroblock.
func Activity(g *grid.Grid, t m2vsyntax.PictureCodingType, distances [2]int64) (mean int64, known bool) {
	count := int64(0)
	for row := range g.Height {
		mbs := g.MBs[row*g.Width : (row+1)*g.Width]
		if lost(mbs) {
			continue
		}
		for i := range mbs {
			motion := int64(ActivityLimit)
			if x, y, valid := Motion(&mbs[i], t, distances); valid {
				motion = min(max(x, -x)+max(y, -y), ActivityLimit)
			}
			mean += motion
			count++
		}
	}
	if known = count > 0; known {
		mean /= count
	}
	return
}

// lost reports whether any of the macroblocks is lost.
func lost(mbs []grid.MB) (ok bool) {
	for i := range mbs {
		if mbs[i].Lost {
			ok = true
			return
		}
	}
	return
}

// Motion returns the motion a macroblock stands for, as motionField.neighbour
// does (motion.go:176-223): the mean over its directions of prediction of its
// vector in units of motion (1/16 half sample) and half lines of the frame.
// A field prediction counts the mean of its two vectors horizontally and
// their sum vertically, as field lines are twice as far apart
// (motion.go:203-207); a dual prime prediction counts as a field prediction
// with its one vector for both fields (motion.go:188-194). The vectors of a
// B picture are scaled to the distance between its reference pictures, given
// by distances (motion.go:208-215); those of P pictures span that distance
// already. All divisions truncate towards zero, as in tsfixer. valid is
// false for intra coded and lost macroblocks, which tell no motion.
func Motion(mb *grid.MB, t m2vsyntax.PictureCodingType, distances [2]int64) (x int64, y int64, valid bool) {
	if mb.Intra || mb.Lost {
		return
	}
	vectors := mb.Vectors
	field := false
	switch mb.Prediction {
	case m2vsyntax.FieldPrediction:
		field = true
	case m2vsyntax.DualPrime:
		field = true
		vectors[1] = vectors[0]
	}
	count := int64(0)
	for direction, used := range [2]bool{mb.Forward, mb.Backward} {
		if !used {
			continue
		}
		first, second := vectors[0][direction], vectors[1][direction]
		dx, dy := int64(first.X)*MotionUnit, int64(first.Y)*MotionUnit
		if field {
			dx = (dx + int64(second.X)*MotionUnit) / 2
			dy += int64(second.Y) * MotionUnit
		}
		if t == m2vsyntax.PictureB {
			distance := distances[direction]
			if direction == m2vsyntax.Backward {
				distance = -distance
			}
			total := distances[0] + distances[1]
			dx, dy = dx*total/distance, dy*total/distance
		}
		x += dx
		y += dy
		count++
	}
	if count == 0 {
		return
	}
	x /= count
	y /= count
	valid = true
	return
}

// sub returns a-b, wrapped on 33 bits into -2^32 to 2^32-1, as
// ts.Timestamp.Sub does.
func sub(a int64, b int64) (d int64) {
	d = (a - b) & (timestampModulo - 1)
	if d >= timestampModulo/2 {
		d -= timestampModulo
	}
	return
}
