package extract_test

import (
	"bytes"
	"compress/flate"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/aethiopicuschan/m2vsyntax"
	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/extract"
	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

// valueArchive returns an archive with the given time stamps and maps of 4
// by 4 values under name, as float16 or float32.
func valueArchive(t *testing.T, name string, pts []int64, maps [][]float32, half bool) (data []byte) {
	t.Helper()
	data = shapedArchive(t, name, pts, maps, half, 4, 4)
	return
}

// shapedArchive returns an archive with the given time stamps and maps of
// width by height values under name, as float16 or float32.
func shapedArchive(t *testing.T, name string, pts []int64, maps [][]float32, half bool, width int, height int) (data []byte) {
	t.Helper()
	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	assert.NoError(t, npz.AddValues(w, "pts", []int{len(pts)}, pts))
	shape := []int{len(maps), height, width}
	var all []float32
	for _, m := range maps {
		all = append(all, m...)
	}
	if half {
		var halves []npz.Float16
		for _, v := range all {
			halves = append(halves, npz.NewFloat16(v))
		}
		assert.NoError(t, npz.AddValues(w, name, shape, halves))
	} else {
		assert.NoError(t, npz.AddValues(w, name, shape, all))
	}
	assert.NoError(t, w.Close())
	data = buffer.Bytes()
	return
}

// load loads values from an archive.
func load(data []byte, key string) (v *extract.ValueFile, err error) {
	v, err = extract.LoadValues(bytes.NewReader(data), int64(len(data)), key)
	return
}

func TestValues(t *testing.T) {
	t.Parallel()

	// P5 lost its last row, as in TestLostRows. The labels of P5 exceed 8
	// except in column 0 of row 3 and those of I2 everywhere; P8 has none.
	units := gop()
	units[3].es = picture(m2vsyntax.PictureP, 5, 0, 1, 2)
	data, _ := transport(units...)
	p5 := repeat(float32(9), 16)
	p5[12] = 4
	labels := valueArchive(t, "d_mean", []int64{pts(2), pts(5)}, [][]float32{repeat(float32(10), 16), p5}, true)
	v, err := load(labels, "label:8")
	if !assert.NoError(t, err) {
		return
	}
	var out bytes.Buffer
	counts, err := extract.Run(bytes.NewReader(data), &out, extract.Options{PID: -1, TempDir: t.TempDir(), Level: flate.BestSpeed, Values: v})
	if !assert.NoError(t, err) {
		return
	}
	assert.Equal(t, 3, counts.AnchorsStored)
	assert.Equal(t, 2, counts.AnchorsWithValues)
	assert.Equal(t, 1, counts.AnchorsWithoutValues)
	arrays, err := npz.Read(bytes.NewReader(out.Bytes()), int64(out.Len()))
	if !assert.NoError(t, err) {
		return
	}
	r := result{arrays: arrays}
	// The values of I2 are masked by its reach, which is empty. Those of P5
	// are 0, 1, 1, 1 in row 3, its reach. B3 averages them with 0 from I2
	// in columns 0 to 2, where its backward vector (-1, 0) reads 1 of 17
	// columns from the left, and takes them backward in column 3.
	value := halves(r, "prop_value", 4)
	assert.Equal(t, []float32{0, 0, 0, 1.0 / 16}, value[8:12])
	assert.InDeltaSlice(t, []float32{0, 8.0 / 17, 0.5, 1}, value[12:16], 1e-3)
}

func TestValueFile(t *testing.T) {
	t.Parallel()

	// The map of time stamp 40 has 8 and the next half precision number,
	// 8 + 1/128, in its first two values: the label is d_mean > 8.
	boundary := make([]float32, 16)
	boundary[0], boundary[1] = 8, 8+1.0/128
	wantBoundary := make([]float32, 16)
	wantBoundary[1] = 1
	maps := [][]float32{repeat(float32(0.25), 16), repeat(float32(9), 16), repeat(float32(0.75), 16), boundary}
	half := valueArchive(t, "d_mean", []int64{10, 20, 10, 40}, maps, true)
	single := valueArchive(t, "visible", []int64{10, 20, 30, 40}, maps, false)
	singleLabels := valueArchive(t, "d_mean", []int64{10, 20, 30, 40}, maps, false)
	// Maps of 8 by 2 macroblocks have as many values as those of 4 by 4.
	wide := shapedArchive(t, "visible", []int64{10}, maps[:1], false, 8, 2)
	testcases := []struct {
		name          string
		data          []byte
		key           string
		pts           int64
		width, height int
		size          int
		want          []float32
		found         bool
		wantErr       bool
	}{
		{name: "label", data: half, key: "label:8", pts: 20, want: repeat(float32(1), 16), found: true},
		{name: "label at the threshold", data: half, key: "label:8", pts: 40, want: wantBoundary, found: true},
		{name: "label below the threshold", data: half, key: "label:9.5", pts: 20, want: repeat(float32(0), 16), found: true},
		{name: "the last repeated time stamp wins", data: half, key: "label:0.5", pts: 10, want: repeat(float32(1), 16), found: true},
		{name: "half precision values", data: half, key: "d_mean", pts: 10, want: repeat(float32(0.75), 16), found: true},
		{name: "single precision values", data: single, key: "visible", pts: 10, want: repeat(float32(0.25), 16), found: true},
		{name: "single precision label at the threshold", data: singleLabels, key: "label:8", pts: 40, want: wantBoundary, found: true},
		{name: "unknown time stamp", data: single, key: "visible", pts: 50},
		{name: "wrong buffer", data: single, key: "visible", pts: 10, size: 4, wantErr: true},
		{name: "maps of another layout", data: wide, key: "visible", pts: 10, wantErr: true},
		{name: "maps of another layout, unknown time stamp", data: wide, key: "visible", pts: 50, wantErr: true},
		{name: "maps of another size", data: single, key: "visible", pts: 10, width: 5, size: 20, wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			v, err := load(tc.data, tc.key)
			if !assert.NoError(t, err) {
				return
			}
			width, height, size := 4, 4, 16
			if tc.width > 0 {
				width = tc.width
			}
			if tc.size > 0 {
				size = tc.size
			}
			dst := make([]float32, size)
			found, err := v.Values(tc.pts, width, height, dst)
			if tc.wantErr {
				assert.ErrorIs(t, err, extract.ErrValues)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, tc.found, found)
			if tc.found {
				assert.Equal(t, tc.want, dst)
			}
		})
	}
}

func TestLoadValuesErrors(t *testing.T) {
	t.Parallel()

	maps := [][]float32{repeat(float32(1), 16)}
	archive := func(add func(w *npz.Writer)) (data []byte) {
		var buffer bytes.Buffer
		w := npz.NewWriter(&buffer, flate.BestSpeed)
		add(w)
		assert.NoError(t, w.Close())
		data = buffer.Bytes()
		return
	}
	testcases := []struct {
		name string
		data []byte
		key  string
	}{
		{name: "no threshold", data: valueArchive(t, "d_mean", []int64{1}, maps, true), key: "label:x"},
		{name: "NaN threshold", data: valueArchive(t, "d_mean", []int64{1}, maps, true), key: "label:NaN"},
		{name: "no such array", data: valueArchive(t, "visible", []int64{1}, maps, true), key: "label:8"},
		{name: "no archive", data: []byte("nothing"), key: "visible"},
		{name: "time stamps of another type", data: archive(func(w *npz.Writer) {
			assert.NoError(t, npz.AddValues(w, "pts", []int{1}, []int32{1}))
			assert.NoError(t, npz.AddValues(w, "visible", []int{1, 4, 4}, repeat(float32(1), 16)))
		}), key: "visible"},
		{name: "maps of integers", data: archive(func(w *npz.Writer) {
			assert.NoError(t, npz.AddValues(w, "pts", []int{1}, []int64{1}))
			assert.NoError(t, npz.AddValues(w, "visible", []int{1, 4, 4}, repeat(uint8(1), 16)))
		}), key: "visible"},
		{name: "maps without rows", data: archive(func(w *npz.Writer) {
			assert.NoError(t, npz.AddValues(w, "pts", []int{1}, []int64{1}))
			assert.NoError(t, npz.AddValues(w, "visible", []int{1, 16}, repeat(float32(1), 16)))
		}), key: "visible"},
		{name: "fewer maps than time stamps", data: archive(func(w *npz.Writer) {
			assert.NoError(t, npz.AddValues(w, "pts", []int{2}, []int64{1, 2}))
			assert.NoError(t, npz.AddValues(w, "visible", []int{1, 4, 4}, repeat(float32(1), 16)))
		}), key: "visible"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := load(tc.data, tc.key)
			assert.ErrorIs(t, err, extract.ErrValues)
		})
	}
}

// failingValues fails for every picture.
type failingValues struct{}

// errValues is the error of failingValues.
var errValues = errors.New("values failed")

// Values fails.
func (failingValues) Values(pts int64, width int, height int, dst []float32) (ok bool, err error) {
	err = errValues
	return
}

func TestValuesError(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	_, err := extract.Run(bytes.NewReader(data), nil, extract.Options{PID: -1, Values: failingValues{}})
	assert.ErrorIs(t, err, errValues)
}

func TestVisit(t *testing.T) {
	t.Parallel()

	data, _ := transport(gop()...)
	var indices []int
	var types []m2vsyntax.PictureCodingType
	visit := func(p *extract.Picture) (err error) {
		indices = append(indices, p.DecodeIndex)
		types = append(types, p.CodingType)
		assert.Len(t, p.Output.Lost, 16)
		assert.Equal(t, 4, p.Grid.Width)
		if p.DecodeIndex == 3 {
			assert.Equal(t, pts(5), p.PTS)
			assert.Equal(t, int64(48), p.Activity)
			assert.True(t, p.ActivityKnown)
		}
		return
	}
	// Without an archive.
	counts, err := extract.Run(bytes.NewReader(data), nil, extract.Options{PID: -1, Visit: visit})
	assert.NoError(t, err)
	assert.Equal(t, 9, counts.Written)
	assert.Equal(t, []int{0, 1, 2, 3, 4, 5, 6, 7, 8}, indices)
	assert.Equal(t, m2vsyntax.PictureB, types[1])

	// An error ends Run.
	stop := errors.New("stop")
	calls := 0
	_, err = extract.Run(bytes.NewReader(data), nil, extract.Options{PID: -1, Visit: func(p *extract.Picture) (err error) {
		calls++
		if p.DecodeIndex == 2 {
			err = stop
		}
		return
	}})
	assert.ErrorIs(t, err, stop)
	assert.Equal(t, 3, calls)
}

func TestOpenValues(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := filepath.Join(dir, "labels.npz")
	assert.NoError(t, os.WriteFile(path, valueArchive(t, "d_mean", []int64{1}, [][]float32{repeat(float32(9), 16)}, true), 0o644))
	bad := filepath.Join(dir, "bad.npz")
	assert.NoError(t, os.WriteFile(bad, []byte("nothing"), 0o644))
	testcases := []struct {
		name    string
		path    string
		key     string
		none    bool
		wantErr bool
	}{
		{name: "none", none: true},
		{name: "labels", path: path, key: "label:8"},
		{name: "path without key", path: path, wantErr: true},
		{name: "key without path", key: "label:8", wantErr: true},
		{name: "missing file", path: filepath.Join(dir, "none.npz"), key: "label:8", wantErr: true},
		{name: "invalid file", path: bad, key: "label:8", wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			v, err := extract.OpenValues(tc.path, tc.key)
			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, tc.none, v == nil)
		})
	}
}

func TestParsePID(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name    string
		in      string
		want    int
		wantErr bool
	}{
		{name: "default", in: "", want: -1},
		{name: "hexadecimal", in: "0x111", want: 0x111},
		{name: "decimal", in: "273", want: 273},
		{name: "out of range", in: "0x1FFF", wantErr: true},
		{name: "negative", in: "-1", wantErr: true},
		{name: "not a number", in: "x", wantErr: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			pid, err := extract.ParsePID(tc.in)
			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, tc.want, pid)
		})
	}
}
