package m2vconceal

import (
	"io/fs"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
)

// WithEmbedded makes New take the files of fsys as the embedded ones, for
// the tests: the weights of model A and, if fsys holds them, those of model
// B.
func WithEmbedded(fsys fs.FS) (o Option) {
	o = func(opts *options) {
		opts.embedded = func() (w *nn.Weights, err error) {
			w, err = weights.Load(fsys)
			return
		}
		opts.embeddedB = func() (w *nn.Weights, err error) {
			w, err = weights.LoadB(fsys)
			return
		}
	}
	return
}

// SetThorough turns the quiet path of Estimate off (on) or back on, for the
// tests that compare the two paths.
func SetThorough(e *Estimator, on bool) {
	e.thorough = on
}
