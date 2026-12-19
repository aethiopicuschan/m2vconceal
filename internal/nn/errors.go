package nn

import "errors"

// The errors of the package. Functions wrap them together with details using
// errors.Join, so that errors.Is matches them.
var (
	// ErrInvalidWeights reports a weights file that cannot be used: a wrong
	// magic number, version or checksum, a malformed header, tensors that do
	// not match the header, values that are not finite, or a read error. The
	// root package exports it as m2vconceal.ErrInvalidWeights.
	ErrInvalidWeights = errors.New("m2vconceal: invalid weights")
	// ErrInput reports inputs of Model.Forward whose sizes do not match the
	// model or the grid.
	ErrInput = errors.New("m2vconceal: invalid network input")
)
