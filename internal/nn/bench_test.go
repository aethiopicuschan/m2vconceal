package nn_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// BenchmarkForward measures a picture of 1440x1088 (90 by 68 macroblocks)
// with 21 input channels, 16 scalars and the default dilations, at widths 16,
// 24 and 32, on one goroutine and in four row bands.
func BenchmarkForward(b *testing.B) {
	const height, width = 68, 90
	for _, c := range []int{16, 24, 32} {
		for _, bands := range []int{1, 4} {
			b.Run(fmt.Sprintf("C=%d/bands=%d", c, bands), func(b *testing.B) {
				model := config{cin: 21, scalars: 16, width: c, dilations: []int{1, 2, 4, 8, 16, 1}}
				rng := rand.New(rand.NewPCG(1, uint64(c)))
				m := nn.New(randomWeights(rng, model), bands)
				defer m.Close()
				x, s, mask := randomInput(rng, model, height, width)
				out := make([]float32, height*width)
				// The first call allocates the buffers.
				if err := m.Forward(height, width, x, s, mask, out); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if err := m.Forward(height, width, x, s, mask, out); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
