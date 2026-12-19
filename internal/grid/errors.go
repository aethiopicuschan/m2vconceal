package grid

import "errors"

// The errors of the package. Build wraps them together with details using
// errors.Join, so that errors.Is matches them.
var (
	// ErrUnsupported reports a picture whose macroblocks the package cannot
	// lay out: one that is no frame picture, has a chroma format other than
	// 4:2:0, a picture coding type other than I, P or B, or a size out of
	// range. The root package exports it as m2vconceal.ErrUnsupported.
	ErrUnsupported = errors.New("m2vconceal: unsupported picture")
)
