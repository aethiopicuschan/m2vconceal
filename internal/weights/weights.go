// Package weights holds the weights of the models that the module ships. It
// embeds the directory data/, which holds the weights file of model A (Path)
// and that of model B (PathB) once trained models are published, and a
// README.md that describes them.
package weights

import (
	"embed"
	"errors"
	"fmt"
	"io/fs"
	"sync"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

const (
	// Path is the path of the weights file of model A in Files.
	Path = "data/model-a.m2vcnn"
	// PathB is the path of the weights file of model B in Files, which
	// takes the decoded frames besides the bitstream.
	PathB = "data/model-b.m2vcnn"
)

// ErrNoModel reports that there is no weights file. The root package exports
// it as m2vconceal.ErrNoModel.
var ErrNoModel = errors.New("m2vconceal: no model")

// Files holds the embedded directory data/.
//
//go:embed data
var Files embed.FS

// Load reads and parses the weights file of model A, at Path in fsys. It
// returns an error that wraps ErrNoModel if there is no such file, and one
// that wraps nn.ErrInvalidWeights if it cannot be read or parsed.
func Load(fsys fs.FS) (w *nn.Weights, err error) {
	w, err = load(fsys, Path)
	return
}

// LoadB reads and parses the weights file of model B, at PathB in fsys, as
// Load does.
func LoadB(fsys fs.FS) (w *nn.Weights, err error) {
	w, err = load(fsys, PathB)
	return
}

// load reads and parses the weights file at path in fsys, as Load does.
func load(fsys fs.FS, path string) (w *nn.Weights, err error) {
	data, err := fs.ReadFile(fsys, path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		err = errors.Join(ErrNoModel, fmt.Errorf("%s is not embedded", path))
		return
	case err != nil:
		err = errors.Join(nn.ErrInvalidWeights, err)
		return
	}
	w, err = nn.Parse(data)
	return
}

// embedded and embeddedB parse the embedded weights once.
var (
	embedded = sync.OnceValues(func() (w *nn.Weights, err error) {
		w, err = Load(Files)
		return
	})
	embeddedB = sync.OnceValues(func() (w *nn.Weights, err error) {
		w, err = LoadB(Files)
		return
	})
)

// Embedded returns the weights of model A in Files, as Load does. They are
// parsed once and shared by all callers, which must not change them.
func Embedded() (w *nn.Weights, err error) {
	w, err = embedded()
	return
}

// EmbeddedB returns the weights of model B in Files, as LoadB does, parsed
// once like those of Embedded.
func EmbeddedB() (w *nn.Weights, err error) {
	w, err = embeddedB()
	return
}
