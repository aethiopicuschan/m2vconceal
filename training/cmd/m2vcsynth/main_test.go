package main

// The tests are in package main, since a command cannot be imported.

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

func TestRun(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	testcases := []struct {
		name    string
		args    []string
		labels  string
		wantErr bool
	}{
		{name: "stream only", args: []string{"-o", filepath.Join(dir, "a.ts")}},
		{name: "with labels", args: []string{"-o", filepath.Join(dir, "b.ts"), "-labels", filepath.Join(dir, "b.npz"), "-seed", "7", "-height", "3"}, labels: filepath.Join(dir, "b.npz")},
		{name: "no output", args: []string{"-seed", "1"}, wantErr: true},
		{name: "extra argument", args: []string{"-o", filepath.Join(dir, "c.ts"), "more"}, wantErr: true},
		{name: "too narrow", args: []string{"-o", filepath.Join(dir, "d.ts"), "-width", "1"}, wantErr: true},
		{name: "unknown flag", args: []string{"-o", filepath.Join(dir, "e.ts"), "-x"}, wantErr: true},
		{name: "unwritable output", args: []string{"-o", filepath.Join(dir, "none", "f.ts")}, wantErr: true},
		{name: "unwritable labels", args: []string{"-o", filepath.Join(dir, "g.ts"), "-labels", filepath.Join(dir, "none", "g.npz")}, wantErr: true},
		{name: "with frames", args: []string{"-o", filepath.Join(dir, "h.ts"), "-frames", filepath.Join(dir, "h.bin")}},
		{name: "unwritable frames", args: []string{"-o", filepath.Join(dir, "i.ts"), "-frames", filepath.Join(dir, "none", "i.bin")}, wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var log bytes.Buffer
			err := run(tc.args, &log)
			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			if !assert.NoError(t, err) {
				return
			}
			assert.Contains(t, log.String(), "pictures")
			if tc.labels == "" {
				return
			}
			data, err := os.ReadFile(tc.labels)
			if !assert.NoError(t, err) {
				return
			}
			arrays, err := npz.Read(bytes.NewReader(data), int64(len(data)))
			if !assert.NoError(t, err) {
				return
			}
			n := arrays["pts"].Shape[0]
			assert.Positive(t, n)
			// A height of 3 codes 4 rows.
			assert.Equal(t, []int{n, 4, 8}, arrays["d_mean"].Shape)
			_, pts := m2vtest.Synthesize(m2vtest.Synthetic{Seed: 7, GOPs: 4, Anchors: 4, Width: 8, Height: 3})
			assert.Equal(t, pts, npz.Decode[int64](arrays["pts"].Data))
		})
	}
}
