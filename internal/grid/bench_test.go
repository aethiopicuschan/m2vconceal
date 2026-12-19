package grid_test

import (
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
)

// BenchmarkBuild measures a P picture of 1440x1088 (90 by 68 macroblocks)
// made of one slice per row with skipped, frame and field predicted
// macroblocks.
func BenchmarkBuild(b *testing.B) {
	const width, height = 90, 68
	p := testPicture(m2vsyntax.PictureP, width)
	in := grid.Input{Syntax: p, MBHeight: height}
	for row := range height {
		w := newSliceWriter(p, 8)
		for column := range width {
			mb := frame(new(mv(int16(column%9-4), int16(row%5-2))), nil)
			switch {
			case column%4 == 1 && column < width-1:
				mb = skip
			case column%4 == 2:
				mb = field(m2vsyntax.Forward, mv(3, -1), 1, mv(-2, 2), 0)
			}
			w.add(0, mb)
		}
		in.Slices = append(in.Slices, grid.Slice{Row: row, Data: w.bytes(), Intact: true})
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := grid.Build(in); err != nil {
			b.Fatal(err)
		}
	}
}
