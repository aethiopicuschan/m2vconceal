package pixel_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
)

// BenchmarkCompute measures a picture of 1440x1080 (90 by 68 macroblocks)
// on 1 and 4 bands, with the anchors moving on every third picture as in a
// stream with two B pictures between the anchors.
func BenchmarkCompute(b *testing.B) {
	const width, height, lines = 90, 68, 1080
	r := rand.New(rand.NewPCG(7, 8))
	anchors := make([]*pixel.Frame, 3)
	for k := range anchors {
		anchors[k] = &pixel.Frame{}
		anchors[k].CopyFrom(randomFrame(r, 16*width, lines))
	}
	cur := randomFrame(r, 16*width, lines)
	x := make([]float32, pixel.Channels*width*height)
	s := make([]float32, pixel.Scalars)
	for _, bands := range []int{1, 4} {
		b.Run(fmt.Sprintf("bands=%d", bands), func(b *testing.B) {
			c := pixel.New(pixel.Options{Bands: bands})
			defer c.Close()
			// The first call grows the buffers.
			if err := c.Compute(cur, anchors[1], anchors[0], width, height, x, s); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			k := 0
			for b.Loop() {
				a := k / 3
				k++
				if err := c.Compute(cur, anchors[(a+1)%3], anchors[a%3], width, height, x, s); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
