// Package inspect lets the tools of the module look at the input of the
// network of an Estimator of the root package, which the public API does not
// expose: training/cmd/m2vcrun dumps it to check the Go features and
// network against the Python ones on real data.
//
// The root package cannot be imported from here, so the hook is installed
// the other way round: the root package sets Attach when it is initialised.
package inspect

// Input is the input of the network that ran for a picture and its output.
type Input struct {
	// Width and Height are the size of the grid in macroblocks.
	Width, Height int
	// ModelB reports that model B ran; model A ran otherwise.
	ModelB bool
	// X holds all channels [C,H,W] and S all scalars of the layout of the
	// model that ran, whatever prefix the model uses: feature.LayoutA
	// (feature.Channels and feature.Scalars) for model A, feature.LayoutB
	// for model B.
	X, S []float32
	// Mask is Lost or Reach, [H,W].
	Mask []bool
	// P is the output of the network, [H,W], masked.
	P []float32
}

// Func receives the input of the network for every picture that runs it.
// The slices are valid during the call only.
type Func func(in *Input)

// Attach installs f on estimator, which must be a *m2vconceal.Estimator; nil
// removes it. It is set by the root package.
var Attach func(estimator any, f Func)
