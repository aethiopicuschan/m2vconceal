package m2vconceal_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal"
)

func TestMap(t *testing.T) {
	t.Parallel()

	m := m2vconceal.Map{Width: 3, Height: 2, Values: []float32{0, 0.25, 0.5, 0.75, 1, 0.5}}
	testcases := []struct {
		name      string
		m         m2vconceal.Map
		threshold float32
		mask      []bool
		coverage  float64
	}{
		{name: "half", m: m, threshold: 0.5, mask: []bool{false, false, false, true, true, false}, coverage: 2.0 / 6},
		{name: "zero excludes zeros", m: m, threshold: 0, mask: []bool{false, true, true, true, true, true}, coverage: 5.0 / 6},
		{name: "below everything", m: m, threshold: -1, mask: []bool{true, true, true, true, true, true}, coverage: 1},
		{name: "one", m: m, threshold: 1, mask: []bool{false, false, false, false, false, false}, coverage: 0},
		{name: "empty", m: m2vconceal.Map{}, threshold: 0.5, mask: []bool{}, coverage: 0},
		{name: "without values", m: m2vconceal.Map{Width: 3, Height: 1}, threshold: 0, mask: []bool{false, false, false}, coverage: 0},
		{name: "without values below 0", m: m2vconceal.Map{Width: 3, Height: 1}, threshold: -0.5, mask: []bool{true, true, true}, coverage: 1},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.mask, tc.m.Mask(tc.threshold))
			assert.InDelta(t, tc.coverage, tc.m.Coverage(tc.threshold), 1e-12)
		})
	}
}

func TestMap_At(t *testing.T) {
	t.Parallel()

	m := m2vconceal.Map{Width: 3, Height: 2, Values: []float32{0, 0.25, 0.5, 0.75, 1, 0.5}}
	testcases := []struct {
		name        string
		m           m2vconceal.Map
		column, row int
		want        float32
		panics      bool
	}{
		{name: "first", column: 0, row: 0, want: 0},
		{name: "end of the first row", column: 2, row: 0, want: 0.5},
		{name: "second row", column: 1, row: 1, want: 1},
		{name: "column beyond the row", column: 3, row: 0, panics: true},
		{name: "negative column", column: -1, row: 1, panics: true},
		{name: "row beyond the map", column: 0, row: 2, panics: true},
		{name: "negative row", column: 0, row: -1, panics: true},
		{name: "without values", m: m2vconceal.Map{Width: 3, Height: 2}, column: 2, row: 1, want: 0},
		{name: "without values, out of range", m: m2vconceal.Map{Width: 3, Height: 2}, column: 3, row: 1, panics: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			if tc.m.Width == 0 {
				tc.m = m
			}
			if tc.panics {
				assert.Panics(t, func() { tc.m.At(tc.column, tc.row) })
				return
			}
			assert.Equal(t, tc.want, tc.m.At(tc.column, tc.row))
		})
	}
}
