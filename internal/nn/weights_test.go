package nn_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"hash/crc32"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// small is a small model with two blocks.
var small = config{cin: 3, scalars: 2, width: 5, dilations: []int{1, 2}}

func TestParse(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(1, 2))
	values := small.values(rng)
	data := file(small.header(), values)
	w, err := nn.Parse(data)
	require.NoError(t, err)
	h := w.Header
	assert.Equal(t, "A", h.Model)
	assert.Equal(t, 1, h.FeatureSchema)
	assert.Equal(t, []int{3, 2, 5}, []int{h.Channels, h.Scalars, h.Width})
	assert.Equal(t, []int{1, 2}, h.Dilations)
	assert.InDelta(t, 0.5, h.Threshold, 0)
	assert.InDelta(t, 8, h.LabelThreshold, 0)
	assert.Equal(t, small.tensors(), h.Tensors)
	assert.Equal(t, map[string]any{"data": "random weights of a test"}, h.Meta)
	// The tensors follow in file order.
	var got []float32
	got = append(got, w.FilmWeight1...)
	got = append(got, w.FilmBias1...)
	got = append(got, w.FilmWeight2...)
	got = append(got, w.FilmBias2...)
	got = append(got, w.StemWeight...)
	got = append(got, w.StemBias...)
	require.Len(t, w.Blocks, 2)
	for _, b := range w.Blocks {
		got = append(got, b.DepthwiseWeight...)
		got = append(got, b.DepthwiseBias...)
		got = append(got, b.PointwiseWeight...)
		got = append(got, b.PointwiseBias...)
	}
	got = append(got, w.HeadWeight...)
	got = append(got, w.HeadBias...)
	assert.Equal(t, values, got)
	assert.Len(t, w.StemWeight, 15)
	assert.Len(t, w.Blocks[1].DepthwiseWeight, 45)

	r, err := nn.Read(bytes.NewReader(data))
	require.NoError(t, err)
	assert.Equal(t, w, r)
}

// errReader fails every read.
type errReader struct{}

// Read returns an error.
func (errReader) Read([]byte) (n int, err error) {
	err = errors.New("read failed")
	return
}

// zeros reads endless zero bytes.
type zeros struct{}

// Read fills p with zeros.
func (zeros) Read(p []byte) (n int, err error) {
	clear(p)
	n = len(p)
	return
}

func TestRead(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name string
		r    io.Reader
		want string
	}{
		{name: "read error", r: errReader{}, want: "read failed"},
		{name: "too large", r: io.LimitReader(zeros{}, nn.MaxSize+1), want: "larger than"},
		{name: "empty", r: bytes.NewReader(nil), want: "too short"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			w, err := nn.Read(tc.r)
			assert.Nil(t, w)
			require.ErrorIs(t, err, nn.ErrInvalidWeights)
			assert.ErrorContains(t, err, tc.want)
		})
	}
}

func TestParseErrors(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(3, 4))
	values := small.values(rng)
	good := file(small.header(), values)
	// with returns the header with a key set, or removed for a nil value.
	with := func(key string, value any) (h map[string]any) {
		h = small.header()
		if value == nil {
			delete(h, key)
		} else {
			h[key] = value
		}
		return
	}
	// patched returns the valid file with bytes changed at offset, and a
	// correct checksum if fix is true.
	patched := func(offset int, b []byte, fix bool) (data []byte) {
		data = bytes.Clone(good)
		copy(data[offset:], b)
		if fix {
			data = assemble(string(data[:8]), binary.LittleEndian.Uint32(data[8:]), data[16:16+binary.LittleEndian.Uint32(data[12:])], values)
		}
		return
	}
	tensors := small.tensors()
	renamed := append([]nn.TensorInfo(nil), tensors...)
	renamed[2].Name = "film.1.weight"
	reshaped := append([]nn.TensorInfo(nil), tensors...)
	reshaped[4].Shape = []int{3, 5}
	nan := append([]float32(nil), values...)
	nan[7] = float32(math.NaN())
	inf := append([]float32(nil), values...)
	inf[len(inf)-1] = float32(math.Inf(-1))
	// raw is the valid header as JSON; prefixed returns a file whose header
	// is raw with members inserted at its start, suffixed one with bytes
	// appended to raw.
	raw, err := json.Marshal(small.header())
	require.NoError(t, err)
	prefixed := func(members string) (data []byte) {
		data = assemble(nn.Magic, nn.Version, []byte("{"+members+","+string(raw[1:])), values)
		return
	}
	suffixed := func(tail string) (data []byte) {
		data = assemble(nn.Magic, nn.Version, []byte(string(raw)+tail), values)
		return
	}
	extraMember := small.tensors()
	withExtra := make([]map[string]any, len(extraMember))
	for i, ti := range extraMember {
		withExtra[i] = map[string]any{"name": ti.Name, "shape": ti.Shape}
	}
	withExtra[3]["dtype"] = "float32"
	// huge has about 4.3e9 values, which overflows an int of 32 bits.
	huge := config{cin: 1, scalars: 1, width: nn.MaxChannels, dilations: make([]int, nn.MaxBlocks)}
	for i := range huge.dilations {
		huge.dilations[i] = 1
	}
	testcases := []struct {
		name string
		data []byte
		want string
	}{
		{name: "too short", data: good[:19], want: "too short"},
		{name: "magic", data: patched(0, []byte("M2VCNM"), true), want: "magic"},
		{name: "version", data: patched(8, []byte{2}, true), want: "version 2"},
		{name: "checksum", data: patched(len(good)-5, []byte{0x55}, false), want: "checksum"},
		{name: "header length", data: assemble(nn.Magic, 1, nil, nil)[:16:16], want: "too short"},
		{name: "header beyond the file", data: func() (d []byte) {
			d = bytes.Clone(good[:len(good)-4])
			binary.LittleEndian.PutUint32(d[12:], uint32(len(d)))
			d = binary.LittleEndian.AppendUint32(d, crc32.ChecksumIEEE(d))
			return
		}(), want: "exceeds the file"},
		{name: "not UTF-8", data: assemble(nn.Magic, 1, []byte("{\"model\":\"\xff\"}"), nil), want: "UTF-8"},
		{name: "not JSON", data: assemble(nn.Magic, 1, []byte("{"), nil), want: "unexpected EOF"},
		{name: "wrong JSON type", data: file(with("channels", "21"), values), want: "unmarshal JSON"},
		{name: "after JSON", data: suffixed(" {}"), want: "after top-level value"},
		{name: "closing brace after JSON", data: suffixed("}"), want: "after top-level value"},
		{name: "closing brackets after JSON", data: suffixed("}}]"), want: "after top-level value"},
		{name: "not an object", data: assemble(nn.Magic, 1, []byte(`[]`), nil), want: "unmarshal JSON"},
		{name: "duplicate key", data: prefixed(`"width":5`), want: `duplicate object member name "width"`},
		{name: "key in other case", data: prefixed(`"CHANNELS":3`), want: `unknown object member name "CHANNELS"`},
		{name: "key only in other case", data: file(func() (h map[string]any) {
			h = with("channels", nil)
			h["Channels"] = 3
			return
		}(), values), want: `lacks the key "channels"`},
		{name: "unknown key", data: prefixed(`"comment":"x"`), want: `unknown object member name "comment"`},
		{name: "missing threshold", data: file(with("threshold", nil), values), want: `lacks the key "threshold"`},
		{name: "missing label threshold", data: file(with("label_threshold", nil), values), want: `lacks the key "label_threshold"`},
		{name: "duplicate meta key", data: file(with("meta", json.RawMessage(`{"a":1,"a":2}`)), values), want: `duplicate object member name "a"`},
		{name: "unknown tensor key", data: file(with("tensors", withExtra), values), want: `unknown object member name "dtype"`},
		{name: "fractional channels", data: file(with("channels", 3.0001), values), want: "unmarshal JSON"},
		{name: "large feature schema", data: file(with("feature_schema", nn.MaxFeatureSchema+1), values), want: "feature schema 2147483648"},
		{name: "too many values", data: file(huge.header(), nil), want: "4306788417 tensor values, more than 16777216"},
		{name: "model", data: file(with("model", "C"), values), want: `model "C", want "A" or "B"`},
		{name: "model in lower case", data: file(with("model", "b"), values), want: `model "b"`},
		{name: "feature schema", data: file(with("feature_schema", 0), values), want: "feature schema 0"},
		{name: "channels", data: file(with("channels", 0), values), want: "0 input channels"},
		{name: "scalars", data: file(with("scalars", nn.MaxChannels+1), values), want: "4097 scalars"},
		{name: "width", data: file(with("width", -1), values), want: "width -1"},
		{name: "no blocks", data: file(with("dilations", []int{}), values), want: "0 blocks"},
		{name: "dilation", data: file(with("dilations", []int{1, 0}), values), want: "dilation 0 of block 1"},
		{name: "large dilation", data: file(with("dilations", []int{nn.MaxDilation + 1, 1}), values), want: "dilation 65537 of block 0"},
		{name: "threshold", data: file(with("threshold", 1.5), values), want: "threshold 1.5"},
		{name: "negative threshold", data: file(with("threshold", -0.5), values), want: "threshold -0.5"},
		{name: "label threshold", data: file(with("label_threshold", -1), values), want: "label threshold -1"},
		{name: "missing meta", data: file(with("meta", nil), values), want: `lacks the key "meta"`},
		{name: "null meta", data: file(with("meta", json.RawMessage(`null`)), values), want: `header key "meta" is null`},
		{name: "null threshold", data: file(with("threshold", json.RawMessage(`null`)), values), want: `header key "threshold" is null`},
		{name: "meta not an object", data: file(with("meta", []int{1}), values), want: "unmarshal JSON"},
		{name: "tensor count", data: file(with("tensors", tensors[:3]), values), want: "3 tensors, want 16"},
		{name: "tensor name", data: file(with("tensors", renamed), values), want: "tensor 2 is film.1.weight"},
		{name: "tensor shape", data: file(with("tensors", reshaped), values), want: "tensor 4 is stem.weight [3 5]"},
		{name: "few values", data: file(small.header(), values[1:]), want: "bytes of tensors"},
		{name: "many values", data: file(small.header(), append(values, 0)), want: "bytes of tensors"},
		{name: "NaN", data: file(small.header(), nan), want: "value 7 is NaN"},
		{name: "infinity", data: file(small.header(), inf), want: "is -Inf"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			w, err := nn.Parse(tc.data)
			assert.Nil(t, w)
			require.ErrorIs(t, err, nn.ErrInvalidWeights)
			assert.ErrorContains(t, err, tc.want)
		})
	}
}

// headerCases is testdata/nn/headers.json: JSON headers that the Go loader
// and training/m2vconceal_train/export.py must both accept or both reject.
type headerCases struct {
	// Format names the format of the file.
	Format string `json:"format"`
	// Values is the number of tensor values of the model of the headers.
	Values int `json:"values"`
	// Cases lists the headers.
	Cases []struct {
		// Name names the case.
		Name string `json:"name"`
		// Header is the raw JSON header.
		Header string `json:"header"`
		// Valid reports whether the header is valid.
		Valid bool `json:"valid"`
	} `json:"cases"`
}

func TestParse_ModelB(t *testing.T) {
	t.Parallel()

	h := small.header()
	h["model"], h["feature_schema"] = nn.ModelB, 2
	w, err := nn.Parse(file(h, small.values(rand.New(rand.NewPCG(3, 4)))))
	require.NoError(t, err)
	assert.Equal(t, nn.ModelB, w.Header.Model)
	assert.Equal(t, 2, w.Header.FeatureSchema)
}

func TestParseHeaderCases(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join(fixtures, "headers.json"))
	require.NoError(t, err)
	var hc headerCases
	require.NoError(t, json.Unmarshal(raw, &hc))
	require.Equal(t, "m2vconceal nn headers 1", hc.Format)
	require.NotEmpty(t, hc.Cases)
	values := make([]float32, hc.Values)
	for _, tc := range hc.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			t.Parallel()

			w, err := nn.Parse(assemble(nn.Magic, nn.Version, []byte(tc.Header), values))
			if tc.Valid {
				require.NoError(t, err)
				assert.Equal(t, 5, w.Header.Width)
			} else {
				assert.Nil(t, w)
				require.ErrorIs(t, err, nn.ErrInvalidWeights)
			}
		})
	}
}
