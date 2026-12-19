package grid_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

func TestFrameVectors(t *testing.T) {
	t.Parallel()

	f, b := m2vsyntax.Forward, m2vsyntax.Backward
	field := grid.MB{Forward: true, Prediction: m2vsyntax.FieldPrediction}
	field.Vectors[0][f] = m2vsyntax.MotionVector{X: 5, Y: 3}
	field.Vectors[1][f] = m2vsyntax.MotionVector{X: 2, Y: -1}
	field.FieldSelect[0][f] = 1
	bField := grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FieldPrediction}
	bField.Vectors[0][f] = m2vsyntax.MotionVector{X: 1, Y: 1}
	bField.Vectors[1][f] = m2vsyntax.MotionVector{X: 1, Y: 1}
	bField.FieldSelect[1][f] = 1
	bField.Vectors[0][b] = m2vsyntax.MotionVector{X: -4, Y: 0}
	bField.Vectors[1][b] = m2vsyntax.MotionVector{X: 4, Y: 0}
	bField.FieldSelect[0][b], bField.FieldSelect[1][b] = 0, 1
	dualPrime := grid.MB{Forward: true, Prediction: m2vsyntax.DualPrime, DMVector: [2]int8{1, -1}}
	dualPrime.Vectors[0][f] = m2vsyntax.MotionVector{X: -3, Y: 2}
	frame := grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FramePrediction}
	frame.Vectors[0][f] = m2vsyntax.MotionVector{X: 7, Y: -9}
	frame.Vectors[0][b] = m2vsyntax.MotionVector{X: -1, Y: 2}
	// Forward: top (-4, 0) from the top field, bottom (1, 0) from the
	// bottom field; backward: (2, 0) for both fields from the same parity.
	forwardDiff := grid.MB{Forward: true, Backward: true, Prediction: m2vsyntax.FieldPrediction}
	forwardDiff.Vectors[0][f] = m2vsyntax.MotionVector{X: -4, Y: 0}
	forwardDiff.Vectors[1][f] = m2vsyntax.MotionVector{X: 1, Y: 0}
	forwardDiff.FieldSelect[1][f] = 1
	forwardDiff.Vectors[0][b] = m2vsyntax.MotionVector{X: 2, Y: 0}
	forwardDiff.Vectors[1][b] = m2vsyntax.MotionVector{X: 2, Y: 0}
	forwardDiff.FieldSelect[1][b] = 1
	huge := grid.MB{Forward: true, Prediction: m2vsyntax.FieldPrediction}
	huge.Vectors[0][f] = m2vsyntax.MotionVector{X: 30000, Y: 0}
	huge.Vectors[1][f] = m2vsyntax.MotionVector{X: -30000, Y: 0}
	testcases := []struct {
		name string
		mb   grid.MB
		mv   [4]int16
		diff int16
	}{
		{name: "lost", mb: grid.MB{Lost: true}},
		{name: "intra", mb: grid.MB{Intra: true, Coded: true}},
		{name: "skipped P", mb: grid.MB{Skipped: true, Forward: true, Prediction: m2vsyntax.FramePrediction}},
		{name: "frame, bidirectional", mb: frame, mv: [4]int16{7, -9, -1, 2}},
		// Top: (5, 2*3 + 2*(1-0)) = (5, 8); bottom: (2, 2*-1 + 2*(0-1)) =
		// (2, -4).
		{name: "field", mb: field, mv: [4]int16{3, 2, 0, 0}, diff: 3 + 12},
		// Forward top (1, 2), bottom (1, 2 + 0) = (1, 2): diff 0;
		// backward top (-4, 0), bottom (4, 0): mean 0, diff 8.
		{name: "field, bidirectional", mb: bField, mv: [4]int16{1, 2, 0, 0}, diff: 8},
		// The mean x of the forward fields, -3/2, rounds towards zero to -1
		// (not down to -2); the difference is the greater one, 5 forward
		// (not the last one, 0 backward).
		{name: "field, bidirectional, greater forward difference", mb: forwardDiff, mv: [4]int16{-1, 0, 2, 0}, diff: 5},
		// Same parity from the coded vector: (-3, 4) for both fields.
		{name: "dual prime", mb: dualPrime, mv: [4]int16{-3, 4, 0, 0}},
		// The difference saturates at the greatest int16.
		{name: "field, saturated difference", mb: huge, mv: [4]int16{0, -1, 0, 0}, diff: 1<<15 - 1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			mv, diff := grid.FrameVectors(&tc.mb)
			assert.Equal(t, tc.mv, mv)
			assert.Equal(t, tc.diff, diff)
		})
	}
}
