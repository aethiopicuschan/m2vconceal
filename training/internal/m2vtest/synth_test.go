package m2vtest_test

import (
	"bytes"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
)

func TestSynthesize(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		s    m2vtest.Synthetic
		rows int
	}{
		{name: "default", s: m2vtest.Synthetic{Seed: 1, GOPs: 4, Anchors: 4, Width: 8, Height: 6}, rows: 6},
		{name: "odd height", s: m2vtest.Synthetic{Seed: 2, GOPs: 3, Anchors: 5, Width: 11, Height: 5}, rows: 6},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			stream, pts := m2vtest.Synthesize(tc.s)
			again, _ := m2vtest.Synthesize(tc.s)
			assert.Equal(t, stream, again, "deterministic")
			other := tc.s
			other.Seed++
			different, _ := m2vtest.Synthesize(other)
			assert.NotEqual(t, stream, different)
			assert.Equal(t, tc.rows, tc.s.Rows())

			// The stream has every kind of macroblock, lost ones and wrong
			// references, and the pictures come with the time stamps.
			var got []int64
			var lost, field, intra, skipped, backward, misref int
			counts, err := extract.Run(bytes.NewReader(stream), nil, extract.Options{PID: m2vtest.VideoPID, Visit: func(p *extract.Picture) (err error) {
				got = append(got, p.PTS)
				assert.Equal(t, tc.s.Width, p.Grid.Width)
				assert.Equal(t, tc.rows, p.Grid.Height)
				for _, mb := range p.Grid.MBs {
					switch {
					case mb.Lost:
						lost++
					case mb.Intra:
						intra++
					case mb.Skipped:
						skipped++
					}
					if mb.Prediction == m2vsyntax.FieldPrediction {
						field++
					}
					if mb.Backward {
						backward++
					}
				}
				if p.Output.Misref[0] {
					misref++
				}
				return
			}})
			assert.NoError(t, err)
			assert.Equal(t, len(pts), counts.Written)
			assert.Equal(t, pts, got)
			for _, n := range []int{lost, field, intra, skipped, backward, misref} {
				assert.Positive(t, n)
			}
		})
	}
}
