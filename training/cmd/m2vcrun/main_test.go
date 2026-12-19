package main

// The tests are in package main, since a command cannot be imported.

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal"
	"github.com/aethiopicuschan/m2vconceal/internal/feature"
	"github.com/aethiopicuschan/m2vconceal/internal/inspect"
	"github.com/aethiopicuschan/m2vconceal/internal/state"
	"github.com/aethiopicuschan/m2vconceal/internal/weights"
	"github.com/aethiopicuschan/m2vconceal/training/internal/es"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// synthetic is the stream of the tests.
var synthetic = m2vtest.Synthetic{Seed: 5, GOPs: 3, Anchors: 3, Width: 6, Height: 4}

// The weights files of the tests: random weights of the parity fixtures.
const (
	// plainWeights has 21 channels and 16 scalars.
	plainWeights = "../../../testdata/nn/c8-9x7.m2vcnn"
	// recurrentWeights has 22 channels and 17 scalars.
	recurrentWeights = "../../../testdata/nn/c10-5x13.m2vcnn"
)

// readArchive reads an archive.
func readArchive(t *testing.T, path string) (arrays map[string]npz.Array) {
	t.Helper()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	arrays, err = npz.Read(bytes.NewReader(data), int64(len(data)))
	require.NoError(t, err)
	return
}

// features holds the network inputs of a picture.
type features struct {
	x, s []float32
}

// reference returns the network inputs of the written pictures of the stream
// by decode index, computed the way training/cmd/m2vcfeat computes them: by
// training/internal/extract and feature.Compute, with the values of the
// reference pictures read from the archive at valuesPath (key visible) if it
// is not empty, as m2vcdata -values reads the estimates of m2vcrun.
func reference(t *testing.T, stream []byte, valuesPath string) (all map[int32]features) {
	t.Helper()
	all = map[int32]features{}
	options := extract.Options{PID: -1, Visit: func(p *extract.Picture) (err error) {
		n := p.Grid.Width * p.Grid.Height
		f := features{x: make([]float32, feature.Channels*n), s: make([]float32, feature.Scalars)}
		err = feature.Compute(p.Grid, p.Output, feature.Picture{CodingType: p.CodingType, Activity: p.Activity, ActivityKnown: p.ActivityKnown}, f.x, f.s)
		all[int32(p.DecodeIndex)] = f
		return
	}}
	if valuesPath != "" {
		var err error
		options.Values, err = extract.OpenValues(valuesPath, "visible")
		require.NoError(t, err)
		require.NoError(t, options.PrepareValues(bytes.NewReader(stream)))
		// The synthetic stream has no ambiguous time stamps, so every
		// reference picture takes its values from the archive.
		require.Empty(t, options.Ambiguous)
	}
	_, err := extract.Run(bytes.NewReader(stream), nil, options)
	require.NoError(t, err)
	return
}

// halves decodes a float16 array.
func halves(a npz.Array) (values []float32) {
	for _, h := range npz.Decode[npz.Float16](a.Data) {
		values = append(values, h.Float32())
	}
	return
}

func TestRun(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	stream, _ := m2vtest.Synthesize(synthetic)
	require.NoError(t, os.WriteFile(input, stream, 0o644))
	// The archive of m2vcdata.
	var bits bytes.Buffer
	_, err := extract.Run(bytes.NewReader(stream), &bits, extract.Options{PID: -1, Level: 1, TempDir: dir})
	require.NoError(t, err)
	want, err := npz.Read(bytes.NewReader(bits.Bytes()), int64(bits.Len()))
	require.NoError(t, err)
	pts := npz.Decode[int64](want["pts"].Data)
	n := len(pts)
	require.Greater(t, n, 20)
	garbage := filepath.Join(dir, "garbage.m2vcnn")
	require.NoError(t, os.WriteFile(garbage, []byte("garbage"), 0o644))
	// The pictures that run the network: displayed, with damage. Two of
	// them are chosen by time stamp.
	var chosen []string
	network := 0
	for row := range n {
		damaged := false
		for _, r := range npz.Decode[uint8](want["reach"].Data)[24*row : 24*row+24] {
			damaged = damaged || r != 0
		}
		if !damaged || !npz.Decode[bool](want["displayed"].Data)[row] {
			continue
		}
		network++
		if len(chosen) < 2 {
			chosen = append(chosen, strconv.FormatInt(pts[row], 10))
		}
	}
	require.Len(t, chosen, 2)
	require.Greater(t, network, 10)
	plainFeatures := reference(t, stream, "")
	list := filepath.Join(dir, "pts.txt")
	require.NoError(t, os.WriteFile(list, []byte(chosen[0]+"\n\n"+chosen[1]+"\n7\n"), 0o644))
	_, statErr := fs.Stat(weights.Files, weights.Path)
	embedded := !errors.Is(statErr, fs.ErrNotExist)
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
		name      string
		args      []string
		dump      string
		dumped    int
		missing   []int64
		recurrent bool
		embedded  bool
		noModel   bool
		wantErr   bool
	}{
		{
			name: "plain with all features dumped",
			args: []string{"-i", input, "-o", out("a.npz"), "-weights", plainWeights, "-dump-features", "1000", "-dump-o", out("a-dump.npz")},
			dump: out("a-dump.npz"), dumped: network,
		},
		{
			name: "recurrent in bands with all features dumped", recurrent: true,
			args: []string{"-i", input, "-o", out("b.npz"), "-weights", recurrentWeights, "-parallelism", "3", "-dump-features", "1000", "-dump-o", out("b-dump.npz"), "-pid", "0x111", "-level", "6", "-tmp", dir},
			dump: out("b-dump.npz"), dumped: network,
		},
		{
			name: "first features dumped",
			args: []string{"-i", input, "-o", out("t.npz"), "-weights", plainWeights, "-dump-features", "3", "-dump-o", out("t-dump.npz")},
			dump: out("t-dump.npz"), dumped: 3,
		},
		{
			name: "features dumped by time stamp",
			args: []string{"-i", input, "-o", out("c.npz"), "-weights", plainWeights, "-dump-pts", "@" + list, "-dump-o", out("c-dump.npz")},
			dump: out("c-dump.npz"), dumped: 2, missing: []int64{7},
		},
		{name: "embedded weights", args: []string{"-i", input, "-o", out("d.npz")}, embedded: true, noModel: !embedded},
		{name: "no arguments", wantErr: true},
		{name: "unknown flag", args: []string{"-x"}, wantErr: true},
		{name: "dump without output", args: []string{"-i", input, "-o", out("e.npz"), "-weights", plainWeights, "-dump-features", "2"}, wantErr: true},
		{name: "dump output without dump", args: []string{"-i", input, "-o", out("f.npz"), "-weights", plainWeights, "-dump-o", out("f-dump.npz")}, wantErr: true},
		{name: "both dumps", args: []string{"-i", input, "-o", out("g.npz"), "-weights", plainWeights, "-dump-features", "2", "-dump-pts", "1", "-dump-o", out("g-dump.npz")}, wantErr: true},
		{name: "negative dump", args: []string{"-i", input, "-o", out("h.npz"), "-weights", plainWeights, "-dump-features", "-2", "-dump-o", out("h-dump.npz")}, wantErr: true},
		{name: "no parallelism", args: []string{"-i", input, "-o", out("i.npz"), "-weights", plainWeights, "-parallelism", "0"}, wantErr: true},
		{name: "invalid PID", args: []string{"-i", input, "-o", out("j.npz"), "-weights", plainWeights, "-pid", "x"}, wantErr: true},
		{name: "other PID", args: []string{"-i", input, "-o", out("k.npz"), "-weights", plainWeights, "-pid", "0x112"}, wantErr: true},
		{name: "invalid list", args: []string{"-i", input, "-o", out("l.npz"), "-weights", plainWeights, "-dump-pts", "x", "-dump-o", out("l-dump.npz")}, wantErr: true},
		{name: "missing list file", args: []string{"-i", input, "-o", out("m.npz"), "-weights", plainWeights, "-dump-pts", "@" + out("none.txt"), "-dump-o", out("m-dump.npz")}, wantErr: true},
		{name: "nothing to dump", args: []string{"-i", input, "-o", out("n.npz"), "-weights", plainWeights, "-dump-pts", "7", "-dump-o", out("n-dump.npz")}, wantErr: true},
		{name: "missing weights", args: []string{"-i", input, "-o", out("o.npz"), "-weights", out("none.m2vcnn")}, wantErr: true},
		{name: "invalid weights", args: []string{"-i", input, "-o", out("p.npz"), "-weights", garbage}, wantErr: true},
		{name: "missing input", args: []string{"-i", out("none.ts"), "-o", out("q.npz"), "-weights", plainWeights}, wantErr: true},
		{name: "empty input", args: []string{"-i", garbage, "-o", out("r.npz"), "-weights", plainWeights}, wantErr: true},
		{name: "unwritable output", args: []string{"-i", input, "-o", filepath.Join(dir, "none", "s.npz"), "-weights", plainWeights}, wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var log bytes.Buffer
			err := run(tc.args, &log)
			if tc.noModel {
				assert.ErrorIs(t, err, m2vconceal.ErrNoModel)
				return
			}
			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			require.NoError(t, err, log.String())
			got := readArchive(t, tc.args[3])
			for _, name := range []string{"pts", "decode_index", "displayed", "coding_type"} {
				assert.Equal(t, want[name], got[name], name)
			}
			assert.Equal(t, []int{n, 4, 6}, got["visible"].Shape)
			visible := halves(got["visible"])
			reach := npz.Decode[uint8](want["reach"].Data)
			displayed := npz.Decode[bool](want["displayed"].Data)
			inside := 0
			for i, v := range visible {
				if reach[i] == 0 || !displayed[i/24] {
					assert.Zero(t, v, "macroblock %d", i)
					continue
				}
				inside++
				assert.Greater(t, v, float32(0), "macroblock %d", i)
			}
			assert.Positive(t, inside)
			var meta map[string]any
			require.NoError(t, json.Unmarshal(got["meta"].Data, &meta))
			// The fixtures have the threshold 0.5; the embedded model is the
			// trained one, whose header gives the threshold and the variant.
			threshold, recurrent := 0.5, tc.recurrent
			if tc.embedded {
				w, err := weights.Embedded()
				require.NoError(t, err)
				threshold, recurrent = w.Header.Threshold, w.Header.Channels == feature.Channels
			}
			assert.Equal(t, threshold, meta["threshold"])
			assert.Equal(t, recurrent, meta["recurrent"])
			assert.Equal(t, float64(Schema), meta["schema"])
			assert.Equal(t, "A", meta["model"].(map[string]any)["model"])
			assert.Nil(t, meta["model"].(map[string]any)["tensors"])
			if tc.dump == "" {
				return
			}
			dump := readArchive(t, tc.dump)
			m := tc.dumped
			assert.Equal(t, []int{m, feature.Channels, 4, 6}, dump["x"].Shape)
			assert.Equal(t, []int{m, feature.Scalars}, dump["s"].Shape)
			assert.Equal(t, []int{m, 4, 6}, dump["mask"].Shape)
			assert.Equal(t, []int{m, 4, 6}, dump["p"].Shape)
			assert.Equal(t, []int{m}, dump["coding_type"].Shape)
			// The dumped inputs are those of the training data; with a
			// recurrent model, the values are the written estimates.
			all := plainFeatures
			if tc.recurrent {
				all = reference(t, stream, tc.args[3])
			}
			x, s := npz.Decode[float32](dump["x"].Data), npz.Decode[float32](dump["s"].Data)
			for k, index := range npz.Decode[int32](dump["decode_index"].Data) {
				f, ok := all[index]
				require.True(t, ok, "picture %d", index)
				assert.Equal(t, f.x, x[k*len(f.x):(k+1)*len(f.x)], "channels of picture %d", index)
				assert.Equal(t, f.s, s[k*len(f.s):(k+1)*len(f.s)], "scalars of picture %d", index)
			}
			// The dumped outputs are the written estimates.
			p := npz.Decode[float32](dump["p"].Data)
			rows := map[int32]int{}
			for row, index := range npz.Decode[int32](want["decode_index"].Data) {
				rows[index] = row
			}
			for k, index := range npz.Decode[int32](dump["decode_index"].Data) {
				row, ok := rows[index]
				require.True(t, ok)
				assert.Equal(t, pts[row], npz.Decode[int64](dump["pts"].Data)[k])
				for j := range 24 {
					assert.Equal(t, npz.NewFloat16(p[24*k+j]).Float32(), visible[24*row+j])
				}
			}
			var dumpMeta map[string]any
			require.NoError(t, json.Unmarshal(dump["meta"].Data, &dumpMeta))
			missing := []int64{}
			for _, v := range dumpMeta["missing"].([]any) {
				missing = append(missing, int64(v.(float64)))
			}
			if tc.missing == nil {
				tc.missing = []int64{}
			}
			assert.Equal(t, tc.missing, missing)
			assert.Equal(t, 0.0, dumpMeta["other_size"])
			assert.Len(t, dumpMeta["channels"], feature.Channels)
		})
	}
}

func TestVisit(t *testing.T) {
	t.Parallel()

	lost := []bool{true, false}
	reach := []bool{true, true}
	result := m2vconceal.Result{
		Displayed: true,
		Lost:      m2vconceal.Map{Width: 2, Height: 1, Values: []float32{1, 0}},
		Reach:     m2vconceal.Map{Width: 2, Height: 1, Values: []float32{1, 1}},
		Visible:   m2vconceal.Map{Width: 2, Height: 1, Values: []float32{0.5, 0.25}},
	}
	testcases := []struct {
		name     string
		index    int
		output   state.Output
		mismatch bool
	}{
		{name: "equal", index: 3, output: state.Output{Displayed: true, Lost: lost, Reach: reach}},
		{name: "another picture", index: 2, output: state.Output{Displayed: true, Lost: lost, Reach: reach}, mismatch: true},
		{name: "displayed", index: 3, output: state.Output{Lost: lost, Reach: reach}, mismatch: true},
		{name: "lost", index: 3, output: state.Output{Displayed: true, Lost: []bool{true, true}, Reach: reach}, mismatch: true},
		{name: "reach", index: 3, output: state.Output{Displayed: true, Lost: lost, Reach: []bool{true, false}}, mismatch: true},
		{name: "size", index: 3, output: state.Output{Displayed: true, Lost: lost, Reach: []bool{true}}, mismatch: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			s := &session{config: config{tmp: t.TempDir(), level: 1}, result: result, index: 3}
			defer func() {
				if s.visible != nil {
					assert.NoError(t, s.visible.Remove())
				}
			}()
			err := s.visit(&extract.Picture{DecodeIndex: tc.index, PTS: 9, Output: &tc.output})
			if tc.mismatch {
				assert.ErrorIs(t, err, ErrMismatch)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, []int64{9}, s.pts)
			assert.Equal(t, []int32{3}, s.decodeIndex)
		})
	}
}

func TestSource(t *testing.T) {
	t.Parallel()

	s := &session{config: config{weights: plainWeights, parallelism: 1}, index: -1}
	require.NoError(t, s.open())
	assert.Len(t, s.digest, 64)
	require.NoError(t, s.source(&extract.Source{DecodeIndex: 4, PTS: 9, DTS: 6, Skip: true, Anchor: state.AnchorYes}))
	assert.Equal(t, 1, s.skipped)
	assert.Equal(t, -1, s.index)
	// A picture the Estimator rejects ends the run.
	err := s.source(&extract.Source{DecodeIndex: 5, PTS: 12, DTS: -1, Picture: &es.Picture{}})
	assert.ErrorIs(t, err, m2vconceal.ErrInvalidPicture)
	assert.Equal(t, 0, s.estimated)
}

func TestDumperSize(t *testing.T) {
	t.Parallel()

	d := &dumper{count: 5, dir: t.TempDir(), found: map[int64]bool{}}
	defer func() {
		assert.NoError(t, d.remove())
	}()
	input := func(width int, height int) (in *inspect.Input) {
		n := width * height
		in = &inspect.Input{Width: width, Height: height, X: make([]float32, feature.Channels*n), S: make([]float32, feature.Scalars), Mask: make([]bool, n), P: make([]float32, n)}
		return
	}
	require.NoError(t, d.add(&extract.Source{DecodeIndex: 1, PTS: 3, Picture: &es.Picture{}}, input(2, 1)))
	// A picture of another size is counted, not dumped.
	require.NoError(t, d.add(&extract.Source{DecodeIndex: 2, PTS: 6, Picture: &es.Picture{}}, input(1, 1)))
	require.NoError(t, d.add(&extract.Source{DecodeIndex: 3, PTS: 9, Picture: &es.Picture{}}, input(2, 1)))
	assert.Equal(t, 1, d.otherSize)
	assert.Equal(t, []int64{3, 9}, d.ptsList)
	assert.Equal(t, []int32{1, 3}, d.decodeIndex)
}
