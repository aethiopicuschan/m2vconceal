package main

// The tests are in package main, since a command cannot be imported.

import (
	"bytes"
	"compress/flate"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// synthetic is the stream of the tests.
var synthetic = m2vtest.Synthetic{Seed: 3, GOPs: 2, Anchors: 3, Width: 6, Height: 4}

func TestRun(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	stream, pts := m2vtest.Synthesize(synthetic)
	assert.NoError(t, os.WriteFile(input, stream, 0o644))
	labels := filepath.Join(dir, "labels.npz")
	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	assert.NoError(t, npz.AddValues(w, "pts", []int{len(pts)}, pts))
	assert.NoError(t, npz.AddValues(w, "d_mean", []int{len(pts), 4, 6}, make([]npz.Float16, len(pts)*24)))
	assert.NoError(t, w.Close())
	assert.NoError(t, os.WriteFile(labels, buffer.Bytes(), 0o644))
	list := filepath.Join(dir, "index.txt")
	assert.NoError(t, os.WriteFile(list, []byte("1\n\n4\n"), 0o644))
	bad := filepath.Join(dir, "bad.txt")
	assert.NoError(t, os.WriteFile(bad, []byte("x\n"), 0o644))
	t.Cleanup(func() {
		files, err := filepath.Glob(filepath.Join(dir, "*.tmp"))
		assert.NoError(t, err)
		assert.Empty(t, files)
	})
	out := func(name string) (path string) {
		path = filepath.Join(dir, name)
		return
	}
	testcases := []struct {
		name    string
		args    []string
		want    []int32
		missing []string
		wantErr bool
	}{
		{name: "all", args: []string{"-i", input, "-o", out("a.npz"), "-all", "-values", labels, "-values-key", "label:8"}, want: []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}},
		{name: "by index from a file", args: []string{"-i", input, "-o", out("b.npz"), "-index", "@" + list}, want: []int32{1, 4}},
		{name: "by time stamp", args: []string{"-i", input, "-o", out("c.npz"), "-pts", strconv.FormatInt(pts[2], 10) + ",1", "-pid", "0x111"}, want: []int32{2}, missing: []string{"pts 1"}},
		{name: "nothing chosen", args: []string{"-i", input, "-o", out("d.npz")}, wantErr: true},
		{name: "nothing found", args: []string{"-i", input, "-o", out("e.npz"), "-index", "1000"}, wantErr: true},
		{name: "invalid list", args: []string{"-i", input, "-o", out("f.npz"), "-pts", "x"}, wantErr: true},
		{name: "invalid list file", args: []string{"-i", input, "-o", out("g.npz"), "-index", "@" + bad}, wantErr: true},
		{name: "missing list file", args: []string{"-i", input, "-o", out("h.npz"), "-index", "@" + out("none.txt")}, wantErr: true},
		{name: "invalid PID", args: []string{"-i", input, "-o", out("i.npz"), "-all", "-pid", "x"}, wantErr: true},
		{name: "values without key", args: []string{"-i", input, "-o", out("j.npz"), "-all", "-values", labels}, wantErr: true},
		{name: "missing input", args: []string{"-i", out("none.ts"), "-o", out("k.npz"), "-all"}, wantErr: true},
		{name: "other PID", args: []string{"-i", input, "-o", out("l.npz"), "-all", "-pid", "0x112"}, wantErr: true},
		{name: "unwritable output", args: []string{"-i", input, "-o", filepath.Join(dir, "none", "m.npz"), "-all"}, wantErr: true},
		{name: "unknown flag", args: []string{"-x"}, wantErr: true},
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
			output := tc.args[3]
			data, err := os.ReadFile(output)
			if !assert.NoError(t, err) {
				return
			}
			arrays, err := npz.Read(bytes.NewReader(data), int64(len(data)))
			if !assert.NoError(t, err) {
				return
			}
			n := len(tc.want)
			assert.Equal(t, tc.want, npz.Decode[int32](arrays["decode_index"].Data))
			assert.Equal(t, []int{n, feature.Channels, 4, 6}, arrays["x"].Shape)
			assert.Equal(t, []int{n, feature.Scalars}, arrays["s"].Shape)
			assert.Equal(t, []int{n, 4, 6}, arrays["mask"].Shape)
			assert.Equal(t, []int{n}, arrays["pts"].Shape)
			assert.Equal(t, []int{n}, arrays["coding_type"].Shape)
			var meta map[string]any
			assert.NoError(t, json.Unmarshal(arrays["meta"].Data, &meta))
			assert.Equal(t, float64(feature.Schema), meta["feature_schema"])
			assert.Len(t, meta["channels"], feature.Channels)
			missing := []string{}
			for _, m := range meta["missing"].([]any) {
				missing = append(missing, m.(string))
			}
			if tc.missing == nil {
				tc.missing = []string{}
			}
			assert.Equal(t, tc.missing, missing)
		})
	}
}
