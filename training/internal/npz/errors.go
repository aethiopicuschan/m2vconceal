package npz

import "errors"

// The errors of the package. Errors it returns wrap one of them together
// with details, using errors.Join, so that errors.Is matches them.
var (
	// ErrSize reports data whose length does not match the shape and data
	// type of its array.
	ErrSize = errors.New("npz: data does not match the shape")
	// ErrName reports an empty or repeated array name.
	ErrName = errors.New("npz: invalid array name")
	// ErrFormat reports a .npy member that the reader does not understand.
	ErrFormat = errors.New("npz: unsupported or malformed .npy data")
	// ErrClosed reports the use of a Stream after it was added or removed.
	ErrClosed = errors.New("npz: stream is closed")
	// ErrMissing reports an array that is not in the archive.
	ErrMissing = errors.New("npz: no such array")
)
