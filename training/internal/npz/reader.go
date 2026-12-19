package npz

import (
	"archive/zip"
	"bytes"
	"errors"
	"io"
	"slices"
	"strings"
)

// Read reads every array of a .npz archive of the given size into memory,
// by name without the .npy suffix. Members that are no .npy files are
// skipped.
func Read(r io.ReaderAt, size int64) (arrays map[string]Array, err error) {
	arrays, err = read(r, size, nil)
	return
}

// ReadArrays reads the named arrays of a .npz archive of the given size into
// memory, leaving the others alone. It returns an error that wraps
// ErrMissing if one of them is not in the archive.
func ReadArrays(r io.ReaderAt, size int64, names ...string) (arrays map[string]Array, err error) {
	if arrays, err = read(r, size, names); err != nil {
		return
	}
	for _, name := range names {
		if _, ok := arrays[name]; !ok {
			err = errors.Join(ErrMissing, errors.New(name))
			return
		}
	}
	return
}

// read reads the arrays with the given names, or all if names is nil.
func read(r io.ReaderAt, size int64, names []string) (arrays map[string]Array, err error) {
	z, err := zip.NewReader(r, size)
	if err != nil {
		err = errors.Join(ErrFormat, err)
		return
	}
	arrays = map[string]Array{}
	for _, f := range z.File {
		name, ok := strings.CutSuffix(f.Name, ".npy")
		if !ok || names != nil && !slices.Contains(names, name) {
			continue
		}
		var a Array
		if a, err = readMember(f); err != nil {
			err = errors.Join(err, errors.New(f.Name))
			return
		}
		arrays[name] = a
	}
	return
}

// maxPrealloc bounds the buffer that readMember allocates up front from the
// size the archive claims, 4 GiB.
const maxPrealloc = 1 << 32

// readMember reads and parses one .npy member.
func readMember(f *zip.File) (a Array, err error) {
	rc, err := f.Open()
	if err != nil {
		return
	}
	defer func() {
		err = errors.Join(err, rc.Close())
	}()
	var b bytes.Buffer
	// ReadFrom needs room for one more read to see the end.
	b.Grow(int(min(f.UncompressedSize64, maxPrealloc)) + bytes.MinRead)
	if _, err = b.ReadFrom(rc); err != nil {
		return
	}
	a, err = ParseNPY(b.Bytes())
	return
}
