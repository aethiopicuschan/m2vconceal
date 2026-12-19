package main

// The tests are in package main, since a command cannot be imported.

import (
	"bytes"
	"compress/flate"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/aethiopicuschan/tsfixer/pkg/ts"
	"github.com/aethiopicuschan/tsfixer/pkg/ts/tstest"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/m2vtest"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// labelArchive returns labels of the picture of stream.
func labelArchive(t *testing.T) (data []byte) {
	t.Helper()
	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	assert.NoError(t, npz.AddValues(w, "pts", []int{1}, []int64{90000}))
	assert.NoError(t, npz.AddValues(w, "d_mean", []int{1, 4, 4}, make([]npz.Float16, 16)))
	assert.NoError(t, w.Close())
	data = buffer.Bytes()
	return
}

// stream returns a transport stream with one intra coded picture of 4x4
// macroblocks on PID 0x111.
func stream() (data []byte) {
	syntax := m2vsyntax.Picture{
		CodingType:   m2vsyntax.PictureI,
		Structure:    m2vsyntax.FramePicture,
		FCode:        [2][2]uint8{{15, 15}, {15, 15}},
		ChromaFormat: m2vsyntax.Chroma420,
		MBWidth:      4,
	}
	es := append(m2vtest.SequenceHeader(m2vtest.Sequence{Width: 64, Height: 48, FrameRateCode: 4}),
		m2vtest.PictureHeader(m2vtest.Picture{Syntax: syntax})...)
	slice := m2vtest.Slice(syntax, 4, 0, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra, m2vtest.Intra)
	for row := range 4 {
		es = append(es, m2vtest.SliceElement(row, slice)...)
	}
	b := tstest.NewBuilder()
	b.AddProgram(ts.Program{Number: 1, PMTPID: 0x1F0, PCRPID: 0x111, Streams: []ts.Stream{{PID: 0x111, Type: ts.StreamTypeMPEG2Video}}}).PSI()
	b.PES(0x111, ts.PES{Header: ts.PESHeader{StreamID: 0xE0, PTS: 90000, DTS: ts.NoTimestamp, Unbounded: true}, Payload: es})
	data = b.Bytes()
	return
}

func TestRun(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	assert.NoError(t, os.WriteFile(input, stream(), 0o644))
	labels := filepath.Join(dir, "labels.npz")
	assert.NoError(t, os.WriteFile(labels, labelArchive(t), 0o644))
	// No temporary files are left behind. The check runs as a cleanup, after
	// the parallel subtests have finished and before dir is removed.
	t.Cleanup(func() {
		files, err := filepath.Glob(filepath.Join(dir, "*.tmp"))
		assert.NoError(t, err)
		assert.Empty(t, files)
	})
	testcases := []struct {
		name    string
		args    []string
		wantErr bool
		rows    int
		values  int
	}{
		{name: "default stream", args: []string{"-i", input, "-o", filepath.Join(dir, "a.npz")}, rows: 1},
		{name: "PID", args: []string{"-i", input, "-o", filepath.Join(dir, "b.npz"), "-pid", "0x111", "-level", "9"}, rows: 1},
		{name: "other PID", args: []string{"-i", input, "-o", filepath.Join(dir, "c.npz"), "-pid", "0x112"}, wantErr: true},
		{name: "invalid PID", args: []string{"-i", input, "-o", filepath.Join(dir, "d.npz"), "-pid", "x"}, wantErr: true},
		{name: "no output", args: []string{"-i", input}, wantErr: true},
		{name: "extra argument", args: []string{"-i", input, "-o", filepath.Join(dir, "e.npz"), "more"}, wantErr: true},
		{name: "missing input", args: []string{"-i", filepath.Join(dir, "none.ts"), "-o", filepath.Join(dir, "f.npz")}, wantErr: true},
		{name: "values", args: []string{"-i", input, "-o", filepath.Join(dir, "g.npz"), "-values", labels, "-values-key", "label:8"}, rows: 1, values: 1},
		{name: "values without a key", args: []string{"-i", input, "-o", filepath.Join(dir, "h.npz"), "-values", labels}, wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var log bytes.Buffer
			err := run(tc.args, io.Discard, &log)
			output := tc.args[len(tc.args)-1]
			for i, a := range tc.args {
				if a == "-o" {
					output = tc.args[i+1]
				}
			}
			if tc.wantErr {
				assert.Error(t, err)
				_, statErr := os.Stat(output)
				assert.True(t, os.IsNotExist(statErr) || output == input)
				return
			}
			if !assert.NoError(t, err) {
				return
			}
			assert.Contains(t, log.String(), "1 pictures written")
			assert.Contains(t, log.String(), fmt.Sprintf("1 reference pictures stored, %d with values, %d without values (0 for an ambiguous PTS)", tc.values, 0))
			info, err := os.Stat(output)
			if !assert.NoError(t, err) {
				return
			}
			assert.Equal(t, os.FileMode(0o644), info.Mode().Perm())
			f, err := os.Open(output)
			if !assert.NoError(t, err) {
				return
			}
			defer f.Close()
			arrays, err := npz.Read(f, info.Size())
			assert.NoError(t, err)
			assert.Equal(t, []int{tc.rows, 4, 4}, arrays["lost"].Shape)
			assert.Contains(t, string(arrays["meta"].Data), `"tool":"m2vcdata"`)
			// The tests are not built with the linker flag of the pipeline.
			assert.Contains(t, string(arrays["meta"].Data), `"go_sources":""`)
		})
	}
}

func TestVersion(t *testing.T) {
	t.Parallel()

	var out, log bytes.Buffer
	assert.NoError(t, run([]string{"-version"}, &out, &log))
	var m map[string]any
	assert.NoError(t, json.Unmarshal(out.Bytes(), &m))
	assert.Equal(t, "m2vcdata", m["tool"])
	// The tests are not built with the linker flag of the pipeline.
	assert.Equal(t, "", m["go_sources"])
	assert.NotContains(t, m, "input")
	assert.Empty(t, log.String())
}

func TestReport(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name    string
		counts  extract.Counts
		warning bool
	}{
		{name: "no gaps", counts: extract.Counts{UnitsWithSuspects: 3}},
		{name: "gap in the last unit only", counts: extract.Counts{UnitsWithGaps: 1, GapAtEnd: true}},
		{name: "gap before the last unit", counts: extract.Counts{UnitsWithGaps: 1}, warning: true},
		{name: "gaps before and in the last unit", counts: extract.Counts{UnitsWithGaps: 2, GapAtEnd: true}, warning: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			var log bytes.Buffer
			report(&log, tc.counts, 1)
			assert.Equal(t, tc.warning, strings.Contains(log.String(), "warning"))
		})
	}
}
