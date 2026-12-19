package es

import "errors"

// The errors of the package. Picture.Err wraps one of them together with
// details, using errors.Join, so that errors.Is matches them.
var (
	// ErrNoSequence reports a picture in front of the first sequence_header
	// of the stream. A decoder does not decode it.
	ErrNoSequence = errors.New("es: picture before the first sequence header")
	// ErrUnsupported reports a picture that the training tools do not
	// describe: a field picture, a chroma format other than 4:2:0, a
	// sequence without sequence_extension (MPEG-1), a picture without
	// picture_coding_extension, or a size out of range.
	ErrUnsupported = errors.New("es: unsupported picture")
	// ErrInvalid reports a header that is too short to be parsed or holds
	// impossible values.
	ErrInvalid = errors.New("es: invalid header")
)
