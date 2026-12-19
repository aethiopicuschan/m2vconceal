package state

import (
	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// Cell is a macroblock of a footprint with its weight, for tests.
type Cell struct {
	// Column and Row locate the macroblock.
	Column, Row int
	// Weight is the share of the samples read from it.
	Weight float64
}

// Footprint returns the footprint of a half of the prediction of direction s
// of a macroblock, for tests.
func Footprint(mb grid.MB, column int, row int, s int, half int, width int, height int) (cells []Cell) {
	for _, c := range footprint(nil, &mb, column, row, s, half, width, height) {
		cells = append(cells, Cell{Column: c.index % width, Row: c.index / width, Weight: c.weight})
	}
	return
}

// Halves returns the number of footprints of the prediction of a macroblock,
// for tests.
func Halves(mb grid.MB) (n int) {
	n = halvesOf(&mb)
	return
}

// Push makes a known reference picture with the given damage the newer one,
// for tests. Its macroblocks have no motion, are neither intra coded nor
// lost, and have their reach as values.
func (t *Tracker) Push(pts int64, dts int64, width int, height int, reach []bool, frac []float32, score []float32) {
	n := width * height
	value := make([]float32, n)
	for i := range n {
		value[i] = flag(reach[i])
	}
	t.older = t.newer
	t.newer = slot{
		known: true, pts: pts, dts: dts, width: width, height: height, reach: reach, frac: frac, score: score,
		motion: make([]float32, n), intra: make([]bool, n), lost: make([]bool, n), value: value,
	}
	t.stored = false
}

// Detail sets the motion, intra and lost flags and values of the macroblocks
// of the newer reference picture, for tests. A nil argument leaves its
// field alone.
func (t *Tracker) Detail(motion []float32, intra []bool, lost []bool, value []float32) {
	if motion != nil {
		t.newer.motion = motion
	}
	if intra != nil {
		t.newer.intra = intra
	}
	if lost != nil {
		t.newer.lost = lost
	}
	if value != nil {
		t.newer.value = value
	}
}

// Newer returns the motion, intra and lost flags and values of the
// macroblocks of the newer reference picture, for tests.
func (t *Tracker) Newer() (motion []float32, intra []bool, lost []bool, value []float32) {
	motion, intra, lost, value = t.newer.motion, t.newer.intra, t.newer.lost, t.newer.value
	return
}

// Motion returns the motion of a macroblock in pixels, for tests.
func Motion(mb grid.MB) (m float32) {
	m = motion(&mb)
	return
}
