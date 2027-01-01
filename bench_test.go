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

// BenchmarkUndamaged measures a picture without damage after undamaged
// ones: a P picture of 1440x1080 (90 by 68 macroblocks) with frame and
// field vectors, skipped and intra macroblocks, or a B picture of the same
// kind in front of it, with the embedded weights. Estimate parses the
// slices and notes the picture (the quiet path); "thorough" turns the quiet
// path off, as Estimate worked up to v0.1.0 save for the reuse of its
// buffers; EstimateIntact takes the picture without parsing it. It reports
// the time per picture and the projection for 108,000 pictures (an hour at
// 29.97 frames per second).
func BenchmarkUndamaged(b *testing.B) {
	const width, height = 90, 68
	moving := func(backward bool) func(int, int) mb {
		return func(column int, row int) (m mb) {
			var back *m2vsyntax.MotionVector
			if backward {
				back = mv(int16(row%3-1), 2)
			}
			m = frame(mv(int16(column%9-4), int16(row%5-2)), back)
			switch {
			case column%4 == 1 && column < width-1:
				m = skip
				if backward {
					m = frame(mv(0, 0), mv(0, 0))
				}
			case column%4 == 2:
				m = field(*mv(3, -1), 1, *mv(-2, 2), 0)
			case column%17 == 5:
				m = intra
			}
			return
		}
	}
	// The pictures in decode order, from P3: P3 B1 B2 P6 B4 B5 and so on,
	// with the time stamps of a stream.
	picture := func(i int) (p *m2vconceal.Picture) {
		group, at := i/3, i%3
		s := shot{t: m2vsyntax.PictureP, frame: 3 * group, dts: 3*group - 3, mb: moving(false)}
		if at > 0 {
			s = shot{t: m2vsyntax.PictureB, frame: 3*group - 3 + at, dts: -1, mb: moving(true)}
		}
		p = s.picture(width, height)
		return
	}
	const pictures = 30
	shots := make([]*m2vconceal.Picture, pictures)
	for i := range shots {
		shots[i] = picture(i + 4)
	}
	i0 := shot{t: m2vsyntax.PictureI, frame: 0, dts: -1}.picture(width, height)
	p3 := picture(3)
	for _, variant := range []string{"thorough", "Estimate", "EstimateIntact"} {
		b.Run(variant, func(b *testing.B) {
			e, err := m2vconceal.New()
			if err != nil {
				b.Fatal(err)
			}
			m2vconceal.SetThorough(e, variant == "thorough")
			estimate := e.Estimate
			if variant == "EstimateIntact" {
				estimate = e.EstimateIntact
			}
			for _, p := range []*m2vconceal.Picture{i0, p3} {
				if _, err = e.Estimate(p); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				// The stream starts over at the I picture behind the last
				// one, as a new group of pictures does.
				if i%pictures == 0 {
					e.Reset()
					for _, p := range []*m2vconceal.Picture{i0, p3} {
						if _, err = e.Estimate(p); err != nil {
							b.Fatal(err)
						}
					}
				}
				if _, err = estimate(shots[i%pictures]); err != nil {
					b.Fatal(err)
				}
				i++
			}
			seconds := b.Elapsed().Seconds() / float64(b.N)
			b.ReportMetric(seconds*1e3, "ms/picture")
			b.ReportMetric(seconds*108000, "s/108k-pictures")
		})
	}
}
