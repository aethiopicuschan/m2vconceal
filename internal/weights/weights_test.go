package weights_test

import (
	"errors"
	"io/fs"
	"os"
	"testing"
	"testing/fstest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
)

func TestLoad(t *testing.T) {
	t.Parallel()

	valid, err := os.ReadFile("../../testdata/nn/c8-9x7.m2vcnn")
	require.NoError(t, err)
	testcases := []struct {
		name    string
		fsys    fs.FS
		noModel bool
		invalid bool
	}{
		{name: "valid", fsys: fstest.MapFS{weights.Path: {Data: valid}}},
		{name: "absent", fsys: fstest.MapFS{"data/README.md": {Data: []byte("readme")}}, noModel: true},
		{name: "empty file system", fsys: fstest.MapFS{}, noModel: true},
		{name: "corrupt", fsys: fstest.MapFS{weights.Path: {Data: valid[:len(valid)-1]}}, invalid: true},
		{name: "directory", fsys: fstest.MapFS{weights.Path + "/x": {Data: valid}}, invalid: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			w, err := weights.Load(tc.fsys)
			assert.Equal(t, tc.noModel, errors.Is(err, weights.ErrNoModel))
			assert.Equal(t, tc.invalid, errors.Is(err, nn.ErrInvalidWeights))
			if tc.noModel || tc.invalid {
				assert.Nil(t, w)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, 8, w.Header.Width)
		})
	}
}

func TestEmbedded(t *testing.T) {
	t.Parallel()

	readme, err := fs.ReadFile(weights.Files, "data/README.md")
	require.NoError(t, err)
	assert.NotEmpty(t, readme)
	_, statErr := fs.Stat(weights.Files, weights.Path)
	w, err := weights.Embedded()
	again, _ := weights.Embedded()
	assert.Same(t, w, again)
	if errors.Is(statErr, fs.ErrNotExist) {
		assert.ErrorIs(t, err, weights.ErrNoModel)
		assert.Nil(t, w)
		return
	}
	require.NoError(t, err)
	assert.Equal(t, nn.ModelName, w.Header.Model)
}
