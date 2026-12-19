package state_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
)

// BenchmarkStep measures a P and a B picture of 1440x1088 (90 by 68
// macroblocks) with field and frame predicted macroblocks at half sample
// positions and a band of lost rows.
func BenchmarkStep(b *testing.B) {
	const width, height = 90, 68
	mbs := func(t m2vsyntax.PictureCodingType) (g *grid.Grid) {
		all := make([]grid.MB, width*height)
		for i := range all {
			switch {
			case i/width >= 30 && i/width < 34:
				all[i] = lost
			case i%3 == 0:
				all[i] = fieldMB(m2vsyntax.Forward, mv(5, -3), 1, mv(-7, 1), 0)
			default:
				all[i] = frameMB(m2vsyntax.Forward, mv(int16(i%17-8), int16(i%9-4)))
			}
			if t == m2vsyntax.PictureB && i%2 == 0 && !all[i].Lost {
				all[i].Backward = true
				all[i].Vectors[0][m2vsyntax.Backward] = mv(3, 3)
				all[i].Vectors[1][m2vsyntax.Backward] = mv(-3, 1)
			}
		}
		g = newGrid(width, height, all...)
		return
	}
	pGrid, bGrid := mbs(m2vsyntax.PictureP), mbs(m2vsyntax.PictureB)
	b.ReportAllocs()
	tracker := state.New()
	frame := int64(0)
	for b.Loop() {
		frame += 3
		tracker.Step(state.Picture{Grid: pGrid, CodingType: m2vsyntax.PictureP, PTS: at(frame), DTS: at(frame - 3), FramePeriod: period, Score: 1})
		tracker.Step(state.Picture{Grid: bGrid, CodingType: m2vsyntax.PictureB, PTS: at(frame - 1), DTS: at(frame - 1), FramePeriod: period})
	}
}
