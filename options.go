package m2vconceal

import (
	"io"

	"github.com/aethiopicuschan/m2vconceal/internal/grid"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
)

// Option configures New.
type Option func(*options)

// options are the settings of New.
type options struct {
	// weights is the weights file to read, nil for the embedded one.
	weights io.Reader
	// parallelism is the number of row bands of the network.
	parallelism int
	// embedded returns the embedded weights; tests replace it.
	embedded func() (w *nn.Weights, err error)
}

// WithWeights makes New read the weights of the model from r, a weights
// file of the format "M2VCNN" version 1, instead of the embedded ones. New
// reads r to its end (at most 64 MiB) and does not close it. A nil r keeps
// the embedded weights.
func WithWeights(r io.Reader) (o Option) {
	o = func(opts *options) {
		opts.weights = r
	}
	return
}

// WithParallelism makes the network run in up to n row bands in parallel,
// on n-1 worker goroutines besides the caller's, which live as long as the
// Estimator. The default is 1, no worker goroutines; values below 1 mean 1,
// and values above 175 (the greatest number of macroblock rows) mean 175.
// The results do not depend on n.
func WithParallelism(n int) (o Option) {
	o = func(opts *options) {
		opts.parallelism = min(max(n, 1), grid.MaxHeight)
	}
	return
}

// defaultOptions returns the settings without options.
func defaultOptions() (o options) {
	o = options{parallelism: 1, embedded: weights.Embedded}
	return
}
