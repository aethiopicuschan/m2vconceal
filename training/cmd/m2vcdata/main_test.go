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

	"github.com/aethiopicuschan/m2vconceal/internal/pixel"
	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/frames"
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
			err := run(tc.args, nil, io.Discard, &log)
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
	assert.NoError(t, run([]string{"-version"}, nil, &out, &log))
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

// readArchive reads an archive.
func readArchive(t *testing.T, path string) (arrays map[string]npz.Array) {
	t.Helper()
	data, err := os.ReadFile(path)
	if !assert.NoError(t, err) {
		return
	}
	arrays, err = npz.Read(bytes.NewReader(data), int64(len(data)))
	assert.NoError(t, err)
	return
}

func TestFrames(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	s := m2vtest.Synthetic{Seed: 5, GOPs: 3, Anchors: 4, Width: 4, Height: 4}
	stream, pts := m2vtest.Synthesize(s)
	input := filepath.Join(dir, "in.ts")
	assert.NoError(t, os.WriteFile(input, stream, 0o644))
	framesData := m2vtest.Frames(s, pts)
	framesPath := filepath.Join(dir, "frames.bin")
	assert.NoError(t, os.WriteFile(framesPath, framesData, 0o644))
	t.Cleanup(func() {
		files, err := filepath.Glob(filepath.Join(dir, "*", "*.tmp"))
		assert.NoError(t, err)
		assert.Empty(t, files)
	})
	testcases := []struct {
		name  string
		args  []string
		stdin bool
		bits  bool
	}{
		{name: "from a file, next to the output", args: []string{"-frames", framesPath, "-o", "bits.npz"}, bits: true},
		{name: "from stdin, without bits", args: []string{"-frames", "-", "-pix", "pix.npz"}, stdin: true},
		{name: "bands", args: []string{"-frames", "-", "-o", "bits.npz", "-pix", "pix.npz", "-bands", "3"}, stdin: true, bits: true},
	}
	var reference map[string]npz.Array
	for k, tc := range testcases {
		sub := filepath.Join(dir, fmt.Sprint(k))
		assert.NoError(t, os.Mkdir(sub, 0o755))
		args := []string{"-i", input}
		for _, a := range tc.args {
			if strings.HasSuffix(a, ".npz") {
				a = filepath.Join(sub, a)
			}
			args = append(args, a)
		}
		var stdin io.Reader
		if tc.stdin {
			stdin = bytes.NewReader(framesData)
		}
		var log bytes.Buffer
		if !assert.NoError(t, run(args, stdin, io.Discard, &log), tc.name) {
			continue
		}
		assert.Contains(t, log.String(), "pictures with a frame")
		_, err := os.Stat(filepath.Join(sub, "bits.npz"))
		assert.Equal(t, tc.bits, err == nil, tc.name)
		pix := readArchive(t, filepath.Join(sub, "pix.npz"))
		if reference == nil {
			reference = pix
			continue
		}
		for _, name := range []string{"pix", "pix_scalars", "b_ok", "pts", "decode_index", "has_frame"} {
			assert.Equal(t, reference[name].Data, pix[name].Data, "%s: %s", tc.name, name)
		}
	}
	checkPix(t, s, filepath.Join(dir, "0", "bits.npz"), reference)
}

// checkPix compares the pixel features of pix.npz with those computed
// directly from the frames of the synthetic stream s, with the anchors
// found from the rows of bits.npz: the last two displayed I and P
// pictures before each picture in decode order.
func checkPix(t *testing.T, s m2vtest.Synthetic, bitsPath string, pix map[string]npz.Array) {
	t.Helper()
	bits := readArchive(t, bitsPath)
	n := bits["pts"].Shape[0]
	h, w := s.Rows(), s.Width
	mbs := h * w
	assert.Equal(t, []int{n, pixel.Channels, h, w}, pix["pix"].Shape)
	assert.Equal(t, []int{n, pixel.Scalars}, pix["pix_scalars"].Shape)
	assert.Equal(t, bits["decode_index"].Data, pix["decode_index"].Data)
	assert.Equal(t, bits["pts"].Data, pix["pts"].Data)
	var meta map[string]any
	assert.NoError(t, json.Unmarshal(pix["meta"].Data, &meta))
	assert.Equal(t, float64(1), meta["pix_schema"])
	assert.Equal(t, float64(pixel.Schema), meta["pixel_schema"])
	assert.Equal(t, "m2vcdata", meta["tool"])
	stamps := npz.Decode[int64](bits["pts"].Data)
	types := npz.Decode[uint8](bits["coding_type"].Data)
	displayed := npz.Decode[bool](bits["displayed"].Data)
	lost := npz.Decode[uint8](bits["lost"].Data)
	reach := npz.Decode[uint8](bits["reach"].Data)
	ok := npz.Decode[bool](pix["b_ok"].Data)
	hasFrame := npz.Decode[bool](pix["has_frame"].Data)
	values := npz.Decode[npz.Float16](pix["pix"].Data)
	scalars := npz.Decode[float32](pix["pix_scalars"].Data)
	frameOf := func(pts int64) (f *pixel.Frame) {
		f = m2vtest.DecodedFrame(16*s.Width, 16*s.Height, s.Seed^uint64(pts))
		return
	}
	computer := pixel.New(pixel.Options{})
	x := make([]float32, pixel.Channels*mbs)
	sc := make([]float32, pixel.Scalars)
	anchors := []int64{-1, -1}
	ready := 0
	for i := range n {
		damaged := false
		for j := range mbs {
			damaged = damaged || lost[i*mbs+j] != 0 || reach[i*mbs+j] != 0
		}
		want := displayed[i] && damaged && anchors[0] >= 0 && anchors[1] >= 0
		assert.Equal(t, want, ok[i], "picture %d", i)
		assert.Equal(t, displayed[i], hasFrame[i], "picture %d", i)
		got := values[i*pixel.Channels*mbs : (i+1)*pixel.Channels*mbs]
		if want {
			ready++
			assert.NoError(t, computer.Compute(frameOf(stamps[i]), frameOf(anchors[0]), frameOf(anchors[1]), w, h, x, sc))
			for j, v := range x {
				assert.Equal(t, v, got[j].Float32(), "picture %d value %d", i, j)
			}
			assert.Equal(t, sc, scalars[i*pixel.Scalars:(i+1)*pixel.Scalars])
		} else {
			assert.Equal(t, make([]npz.Float16, len(got)), got, "picture %d", i)
		}
		if displayed[i] && (types[i] == 1 || types[i] == 2) {
			anchors = []int64{stamps[i], anchors[0]}
		}
	}
	assert.Positive(t, ready)
	assert.Less(t, ready, n)
}

func TestFramesErrors(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	assert.NoError(t, os.WriteFile(input, stream(), 0o644))
	bad := filepath.Join(dir, "bad.bin")
	assert.NoError(t, os.WriteFile(bad, []byte("not frames"), 0o644))
	// Frames for the picture of stream, presented at 90000, and an invalid
	// record after it.
	var b bytes.Buffer
	fw := frames.NewWriter(&b)
	assert.NoError(t, fw.Write(90000, m2vtest.DecodedFrame(64, 64, 1)))
	truncated := filepath.Join(dir, "truncated.bin")
	assert.NoError(t, os.WriteFile(truncated, append(b.Bytes(), 1, 2, 3), 0o644))
	testcases := []struct {
		name string
		args []string
	}{
		{name: "pix without frames", args: []string{"-i", input, "-o", filepath.Join(dir, "a.npz"), "-pix", filepath.Join(dir, "a-pix.npz")}},
		{name: "frames without outputs", args: []string{"-i", input, "-frames", bad}},
		{name: "no bands", args: []string{"-i", input, "-frames", bad, "-pix", filepath.Join(dir, "b.npz"), "-bands", "0"}},
		{name: "missing frames", args: []string{"-i", input, "-frames", filepath.Join(dir, "none.bin"), "-pix", filepath.Join(dir, "c.npz")}},
		{name: "invalid frames", args: []string{"-i", input, "-frames", bad, "-o", filepath.Join(dir, "d.npz")}},
		{name: "invalid rest of the frames", args: []string{"-i", input, "-frames", truncated, "-o", filepath.Join(dir, "e.npz")}},
		{name: "unwritable pix", args: []string{"-i", input, "-frames", truncated, "-pix", filepath.Join(dir, "none", "f.npz")}},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Error(t, run(tc.args, nil, io.Discard, io.Discard))
		})
	}
	// Nothing is left behind.
	t.Cleanup(func() {
		files, err := filepath.Glob(filepath.Join(dir, "*.npz*"))
		assert.NoError(t, err)
		assert.Empty(t, files)
	})
}

func TestFramesPairing(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	assert.NoError(t, os.WriteFile(input, stream(), 0o644))
	// A frame presented at 45000, although the picture of stream is
	// presented at 90000.
	var b bytes.Buffer
	fw := frames.NewWriter(&b)
	assert.NoError(t, fw.Write(45000, m2vtest.DecodedFrame(64, 64, 1)))
	assert.NoError(t, fw.Close())
	testcases := []struct {
		name   string
		frames []byte
		args   []string
		fails  bool
	}{
		{name: "time stamps that never match", frames: b.Bytes(), fails: true},
		{name: "stream of frames that ends at once", frames: []byte(frames.Magic), fails: true},
		{name: "check off", frames: b.Bytes(), args: []string{"-min-paired", "0"}},
	}
	for k, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			output := filepath.Join(dir, fmt.Sprintf("%d.npz", k))
			args := append([]string{"-i", input, "-frames", "-", "-pix", output}, tc.args...)
			err := run(args, bytes.NewReader(tc.frames), io.Discard, io.Discard)
			_, statErr := os.Stat(output)
			if tc.fails {
				assert.ErrorIs(t, err, frames.ErrPairing)
				assert.ErrorIs(t, statErr, os.ErrNotExist)
				return
			}
			assert.NoError(t, err)
			assert.NoError(t, statErr)
		})
	}
}

func TestFramesWithoutPictures(t *testing.T) {
	t.Parallel()

	// A stream without pictures gives empty arrays.
	dir := t.TempDir()
	input := filepath.Join(dir, "in.ts")
	b := tstest.NewBuilder()
	b.AddProgram(ts.Program{Number: 1, PMTPID: 0x1F0, PCRPID: 0x111, Streams: []ts.Stream{{PID: 0x111, Type: ts.StreamTypeMPEG2Video}}}).PSI()
	assert.NoError(t, os.WriteFile(input, b.Bytes(), 0o644))
	output := filepath.Join(dir, "pix.npz")
	assert.NoError(t, run([]string{"-i", input, "-frames", "-", "-pix", output}, bytes.NewReader([]byte(frames.Magic)), io.Discard, io.Discard))
	pix := readArchive(t, output)
	assert.Equal(t, []int{0, pixel.Channels, 0, 0}, pix["pix"].Shape)
}
