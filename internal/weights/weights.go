// Package weights holds the weights of model A that the module ships. It
// embeds the directory data/, which holds the weights file Path once a
// trained model is published, and a README.md that describes it.
package weights

import (
	"embed"
	"errors"
	"fmt"
	"io/fs"
	"sync"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// Path is the path of the weights file in Files.
const Path = "data/model-a.m2vcnn"

// ErrNoModel reports that there is no weights file. The root package exports
// it as m2vconceal.ErrNoModel.
var ErrNoModel = errors.New("m2vconceal: no model")

// Files holds the embedded directory data/.
//
//go:embed data
var Files embed.FS

// Load reads and parses the weights file at Path in fsys. It returns an error
// that wraps ErrNoModel if there is no such file, and one that wraps
// nn.ErrInvalidWeights if it cannot be read or parsed.
func Load(fsys fs.FS) (w *nn.Weights, err error) {
	data, err := fs.ReadFile(fsys, Path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		err = errors.Join(ErrNoModel, fmt.Errorf("%s is not embedded", Path))
		return
	case err != nil:
		err = errors.Join(nn.ErrInvalidWeights, err)
		return
	}
	w, err = nn.Parse(data)
	return
}

// embedded parses the embedded weights once.
var embedded = sync.OnceValues(func() (w *nn.Weights, err error) {
	w, err = Load(Files)
	return
})

// Embedded returns the weights in Files, as Load does. They are parsed once
// and shared by all callers, which must not change them.
func Embedded() (w *nn.Weights, err error) {
	w, err = embedded()
	return
}
