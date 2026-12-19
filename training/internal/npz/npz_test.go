package npz_test

import (
	"archive/zip"
	"bytes"
	"compress/flate"
	"encoding/binary"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/aethiopicuschan/m2vconceal/training/internal/npz"
)

func TestFloat16(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		in   float32
		want npz.Float16
	}{
		{name: "zero", in: 0, want: 0x0000},
		{name: "negative zero", in: float32(math.Copysign(0, -1)), want: 0x8000},
		{name: "one", in: 1, want: 0x3C00},
		{name: "minus two", in: -2, want: 0xC000},
		{name: "one half", in: 0.5, want: 0x3800},
		{name: "one third", in: 1.0 / 3, want: 0x3555},
		{name: "largest", in: 65504, want: 0x7BFF},
		{name: "rounds up to infinity", in: 65520, want: 0x7C00},
		{name: "overflow", in: 1e6, want: 0x7C00},
		{name: "infinity", in: float32(math.Inf(-1)), want: 0xFC00},
		{name: "NaN", in: float32(math.NaN()), want: 0x7E00},
		{name: "tie rounds to even down", in: 1 + 1.0/2048, want: 0x3C00},
		{name: "tie rounds to even up", in: 1 + 3.0/2048, want: 0x3C02},
		{name: "above tie rounds up", in: 1 + 1.0/2048 + 1.0/65536, want: 0x3C01},
		{name: "smallest normal", in: 1.0 / 16384, want: 0x0400},
		{name: "largest subnormal", in: 1023.0 / (1 << 24), want: 0x03FF},
		{name: "subnormal rounds into normal", in: 1023.75 / (1 << 24), want: 0x0400},
		{name: "smallest subnormal", in: 1.0 / (1 << 24), want: 0x0001},
		{name: "half of smallest subnormal ties to zero", in: 0.5 / (1 << 24), want: 0x0000},
		{name: "above half of smallest subnormal", in: 0.75 / (1 << 24), want: 0x0001},
		{name: "underflow", in: 1e-10, want: 0x0000},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			assert.Equal(t, tc.want, npz.NewFloat16(tc.in))
		})
	}
}

func TestFloat16RoundTrip(t *testing.T) {
	t.Parallel()

	for h := range 1 << 16 {
		f := npz.Float16(h)
		v := f.Float32()
		if v != v {
			assert.True(t, math.IsNaN(float64(npz.NewFloat16(v).Float32())), h)
			continue
		}
		assert.Equal(t, f, npz.NewFloat16(v), h)
	}
}

func TestHeader(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name  string
		dtype npz.DType
		shape []int
		dict  string
	}{
		{name: "scalar", dtype: npz.F4, shape: nil, dict: "{'descr': '<f4', 'fortran_order': False, 'shape': (), }"},
		{name: "vector", dtype: npz.U1, shape: []int{3}, dict: "{'descr': '|u1', 'fortran_order': False, 'shape': (3,), }"},
		{name: "matrix", dtype: npz.I8, shape: []int{2, 0, 4}, dict: "{'descr': '<i8', 'fortran_order': False, 'shape': (2, 0, 4), }"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			h := npz.Header(tc.dtype, tc.shape)
			assert.Equal(t, 0, len(h)%64)
			assert.Equal(t, "\x93NUMPY\x01\x00", string(h[:8]))
			assert.Equal(t, len(h)-10, int(binary.LittleEndian.Uint16(h[8:])))
			assert.Equal(t, byte('\n'), h[len(h)-1])
			assert.Equal(t, tc.dict, strings.TrimRight(string(h[10:]), " \n"))
			a, err := npz.ParseNPY(append(h, make([]byte, product(tc.shape)*tc.dtype.Size())...))
			assert.NoError(t, err)
			assert.Equal(t, tc.dtype, a.DType)
			assert.Equal(t, len(tc.shape), len(a.Shape))
		})
	}
}

// product returns the product of the dimensions.
func product(shape []int) (n int) {
	n = 1
	for _, d := range shape {
		n *= d
	}
	return
}

// read reads an archive back and checks that every member is deflated.
func read(t *testing.T, data []byte) (arrays map[string]npz.Array) {
	t.Helper()
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if !assert.NoError(t, err) {
		return
	}
	for _, f := range z.File {
		assert.Equal(t, zip.Deflate, f.Method, f.Name)
		assert.True(t, strings.HasSuffix(f.Name, ".npy"), f.Name)
	}
	arrays, err = npz.Read(bytes.NewReader(data), int64(len(data)))
	assert.NoError(t, err)
	return
}

func TestAddValues(t *testing.T) {
	t.Parallel()

	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	assert.NoError(t, npz.AddValues(w, "u1", []int{2, 2}, []uint8{0, 1, 254, 255}))
	assert.NoError(t, npz.AddValues(w, "i1", []int{3}, []int8{-128, 0, 127}))
	assert.NoError(t, npz.AddValues(w, "i2", []int{2}, []int16{-32768, 32767}))
	assert.NoError(t, npz.AddValues(w, "i4", []int{2}, []int32{-1, 1 << 30}))
	assert.NoError(t, npz.AddValues(w, "i8", []int{2}, []int64{-1, 1 << 40}))
	assert.NoError(t, npz.AddValues(w, "f2", []int{2}, []npz.Float16{npz.NewFloat16(0.25), npz.NewFloat16(-3)}))
	assert.NoError(t, npz.AddValues(w, "f4", []int{1, 2}, []float32{1.5, -0.125}))
	assert.NoError(t, npz.AddValues(w, "b1", []int{3}, []bool{true, false, true}))
	assert.NoError(t, w.Close())

	arrays := read(t, buffer.Bytes())
	assert.Len(t, arrays, 8)
	assert.Equal(t, npz.U1, arrays["u1"].DType)
	assert.Equal(t, []int{2, 2}, arrays["u1"].Shape)
	assert.Equal(t, []uint8{0, 1, 254, 255}, npz.Decode[uint8](arrays["u1"].Data))
	assert.Equal(t, []int8{-128, 0, 127}, npz.Decode[int8](arrays["i1"].Data))
	assert.Equal(t, []int16{-32768, 32767}, npz.Decode[int16](arrays["i2"].Data))
	assert.Equal(t, []int32{-1, 1 << 30}, npz.Decode[int32](arrays["i4"].Data))
	assert.Equal(t, []int64{-1, 1 << 40}, npz.Decode[int64](arrays["i8"].Data))
	halves := npz.Decode[npz.Float16](arrays["f2"].Data)
	assert.Equal(t, []float32{0.25, -3}, []float32{halves[0].Float32(), halves[1].Float32()})
	assert.Equal(t, npz.F2, arrays["f2"].DType)
	assert.Equal(t, []float32{1.5, -0.125}, npz.Decode[float32](arrays["f4"].Data))
	assert.Equal(t, []int{1, 2}, arrays["f4"].Shape)
	assert.Equal(t, []bool{true, false, true}, npz.Decode[bool](arrays["b1"].Data))
	assert.Equal(t, npz.B1, arrays["b1"].DType)
}

func TestAddErrors(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name  string
		add   func(w *npz.Writer) (err error)
		want  error
		first bool
	}{
		{name: "too few bytes", add: func(w *npz.Writer) error { return w.Add("a", npz.I4, []int{2}, make([]byte, 7)) }, want: npz.ErrSize},
		{name: "unknown data type", add: func(w *npz.Writer) error { return w.Add("a", "<c8", []int{1}, make([]byte, 8)) }, want: npz.ErrSize},
		{name: "empty name", add: func(w *npz.Writer) error { return npz.AddValues(w, "", []int{1}, []uint8{1}) }, want: npz.ErrName},
		{name: "repeated name", add: func(w *npz.Writer) error { return npz.AddValues(w, "x", []int{1}, []uint8{1}) }, want: npz.ErrName, first: true},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			w := npz.NewWriter(&bytes.Buffer{}, flate.BestSpeed)
			if tc.first {
				assert.NoError(t, npz.AddValues(w, "x", []int{1}, []uint8{0}))
			}
			assert.ErrorIs(t, tc.add(w), tc.want)
		})
	}
}

func TestStream(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name  string
		rows  int
		level int
	}{
		{name: "empty", rows: 0, level: flate.BestSpeed},
		{name: "one row", rows: 1, level: flate.BestSpeed},
		{name: "many rows, fastest", rows: 3000, level: flate.BestSpeed},
		{name: "many rows, stored", rows: 3000, level: flate.NoCompression},
		{name: "many rows, best", rows: 3000, level: flate.BestCompression},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			dir := t.TempDir()
			random := rand.New(rand.NewPCG(1, uint64(tc.rows)))
			inner := []int{3, 5}
			var want []int16
			s, err := npz.NewStream(dir, npz.I2, inner, tc.level)
			if !assert.NoError(t, err) {
				return
			}
			for range tc.rows {
				row := make([]int16, 15)
				for i := range row {
					if random.IntN(4) == 0 {
						row[i] = int16(random.IntN(1 << 16))
					}
				}
				want = append(want, row...)
				// Rows may be written in pieces.
				data := npz.Append(nil, row...)
				_, err = s.Write(data[:7])
				assert.NoError(t, err)
				_, err = s.Write(data[7:])
				assert.NoError(t, err)
			}
			assert.Equal(t, tc.rows, s.Rows())

			var buffer bytes.Buffer
			w := npz.NewWriter(&buffer, tc.level)
			assert.NoError(t, npz.AddValues(w, "before", []int{2}, []float32{1, 2}))
			assert.NoError(t, w.AddStream("data", s))
			assert.NoError(t, npz.AddValues(w, "after", []int{1}, []bool{true}))
			assert.NoError(t, w.Close())
			files, err := os.ReadDir(dir)
			assert.NoError(t, err)
			assert.Empty(t, files)
			_, err = s.Write([]byte{1})
			assert.ErrorIs(t, err, npz.ErrClosed)

			arrays := read(t, buffer.Bytes())
			assert.Equal(t, []int{tc.rows, 3, 5}, arrays["data"].Shape)
			assert.Equal(t, npz.I2, arrays["data"].DType)
			if tc.rows == 0 {
				assert.Empty(t, arrays["data"].Data)
			} else {
				assert.Equal(t, want, npz.Decode[int16](arrays["data"].Data))
			}
			assert.Equal(t, []float32{1, 2}, npz.Decode[float32](arrays["before"].Data))
			assert.Equal(t, []bool{true}, npz.Decode[bool](arrays["after"].Data))
		})
	}
}

func TestStreamPartialRow(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	s, err := npz.NewStream(dir, npz.I4, []int{2}, flate.BestSpeed)
	if !assert.NoError(t, err) {
		return
	}
	_, err = s.Write(make([]byte, 12))
	assert.NoError(t, err)
	w := npz.NewWriter(&bytes.Buffer{}, flate.BestSpeed)
	assert.ErrorIs(t, w.AddStream("x", s), npz.ErrSize)
	files, err := os.ReadDir(dir)
	assert.NoError(t, err)
	assert.Empty(t, files)
}

func TestDeterministic(t *testing.T) {
	t.Parallel()

	write := func() (data []byte) {
		var buffer bytes.Buffer
		w := npz.NewWriter(&buffer, flate.BestSpeed)
		s, err := npz.NewStream(t.TempDir(), npz.U1, []int{4}, flate.BestSpeed)
		assert.NoError(t, err)
		_, err = s.Write([]byte{1, 2, 3, 4, 5, 6, 7, 8})
		assert.NoError(t, err)
		assert.NoError(t, w.AddStream("s", s))
		assert.NoError(t, npz.AddValues(w, "a", []int{2}, []int64{1, 2}))
		assert.NoError(t, w.Close())
		data = buffer.Bytes()
		return
	}
	assert.Equal(t, write(), write())
}

func TestCRC32Combine(t *testing.T) {
	t.Parallel()

	random := rand.New(rand.NewPCG(7, 7))
	testcases := []struct {
		name       string
		len1, len2 int
	}{
		{name: "both empty", len1: 0, len2: 0},
		{name: "second empty", len1: 10, len2: 0},
		{name: "first empty", len1: 0, len2: 10},
		{name: "one byte each", len1: 1, len2: 1},
		{name: "odd lengths", len1: 63, len2: 1001},
		{name: "long", len1: 128, len2: 1 << 20},
	}
	for _, tc := range testcases {
		data := make([]byte, tc.len1+tc.len2)
		for i := range data {
			data[i] = byte(random.Uint32())
		}
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			a, b := data[:tc.len1], data[tc.len1:]
			got := npz.CRC32Combine(crc32.ChecksumIEEE(a), crc32.ChecksumIEEE(b), int64(len(b)))
			assert.Equal(t, crc32.ChecksumIEEE(data), got)
		})
	}
}

func TestParseNPYErrors(t *testing.T) {
	t.Parallel()

	valid := npz.Header(npz.U1, []int{2})
	testcases := []struct {
		name string
		data []byte
		want error
	}{
		{name: "no magic", data: []byte("NUMPY\x01\x00\x00\x00"), want: npz.ErrFormat},
		{name: "version 3", data: append([]byte("\x93NUMPY\x03\x00"), valid[8:]...), want: npz.ErrFormat},
		{name: "truncated header", data: valid[:20], want: npz.ErrFormat},
		{name: "fortran order", data: bytes.Replace(append(valid, 0, 0), []byte("False"), []byte("True "), 1), want: npz.ErrFormat},
		{name: "unknown data type", data: bytes.Replace(append(valid, 0, 0), []byte("|u1"), []byte("<c8"), 1), want: npz.ErrFormat},
		{name: "too little data", data: append(valid, 0), want: npz.ErrSize},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := npz.ParseNPY(tc.data)
			assert.ErrorIs(t, err, tc.want)
		})
	}
}

func TestReadArrays(t *testing.T) {
	t.Parallel()

	var buffer bytes.Buffer
	w := npz.NewWriter(&buffer, flate.BestSpeed)
	assert.NoError(t, npz.AddValues(w, "a", []int{2}, []uint8{1, 2}))
	assert.NoError(t, npz.AddValues(w, "b", []int{1}, []int64{7}))
	assert.NoError(t, w.Close())
	data := buffer.Bytes()
	testcases := []struct {
		name    string
		data    []byte
		names   []string
		want    []string
		wantErr error
	}{
		{name: "one", data: data, names: []string{"b"}, want: []string{"b"}},
		{name: "both", data: data, names: []string{"a", "b"}, want: []string{"a", "b"}},
		{name: "missing", data: data, names: []string{"a", "c"}, wantErr: npz.ErrMissing},
		{name: "no archive", data: []byte("not a zip file"), names: []string{"a"}, wantErr: npz.ErrFormat},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			arrays, err := npz.ReadArrays(bytes.NewReader(tc.data), int64(len(tc.data)), tc.names...)
			if tc.wantErr != nil {
				assert.ErrorIs(t, err, tc.wantErr)
				return
			}
			assert.NoError(t, err)
			assert.Len(t, arrays, len(tc.want))
			for _, name := range tc.want {
				assert.Contains(t, arrays, name)
			}
		})
	}
}
