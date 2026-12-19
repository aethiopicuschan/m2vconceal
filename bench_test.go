package m2vconceal_test

import (
	"bytes"
	"os"
	"strconv"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"

	"github.com/aethiopicuschan/m2vconceal"
)

// BenchmarkEstimate measures Estimate on a damaged P picture of 1440x1080
// (90 by 68 macroblocks) with frame and field vectors, skipped and intra
// macroblocks and 6 lost rows, after an intact I picture, with the random
// weights of testdata/nn/c24-90x68.m2vcnn (C=24, six blocks, 21 channels,
// 16 scalars), on one goroutine and in four row bands. Every iteration is a
// further P picture, so the damage reaches most of the picture and the
// network always runs. It reports the time per picture and the projection
// for 81,000 pictures (45 minutes at 29.97 frames per second).
func BenchmarkEstimate(b *testing.B) {
	const width, height = 90, 68
	weights, err := os.ReadFile("testdata/nn/c24-90x68.m2vcnn")
	if err != nil {
		b.Fatal(err)
	}
	moving := func(column int, row int) (m mb) {
		m = frame(mv(int16(column%9-4), int16(row%5-2)), nil)
		switch {
		case column%4 == 1 && column < width-1:
			m = skip
		case column%4 == 2:
			m = field(*mv(3, -1), 1, *mv(-2, 2), 0)
		case column%17 == 5:
			m = intra
		}
		return
	}
	i := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(width, height)
	p := shot{t: m2vsyntax.PictureP, frame: 3, dts: 0, lost: []int{20, 21, 22, 40, 41, 50}, mb: moving}.picture(width, height)
	p.PTS, p.DTS = -1, -1
	for _, n := range []int{1, 4} {
		b.Run("parallelism="+strconv.Itoa(n), func(b *testing.B) {
			e, err := m2vconceal.New(m2vconceal.WithWeights(bytes.NewReader(weights)), m2vconceal.WithParallelism(n))
			if err != nil {
				b.Fatal(err)
			}
			if _, err = e.Estimate(i); err != nil {
				b.Fatal(err)
			}
			// The first P picture sizes the buffers.
			if _, err = e.Estimate(p); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err = e.Estimate(p); err != nil {
					b.Fatal(err)
				}
			}
			seconds := b.Elapsed().Seconds() / float64(b.N)
			b.ReportMetric(seconds*1e3, "ms/picture")
			b.ReportMetric(seconds*81000/60, "min/81k-pictures")
		})
	}
}
