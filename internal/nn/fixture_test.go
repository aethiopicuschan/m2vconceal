package nn_test

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal/internal/f16"
	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// fixtures is the directory of the PyTorch parity fixtures, written by
// training/m2vconceal_train/gen_nn_fixtures.py.
const fixtures = "../../testdata/nn"

// manifest is the fixtures.json of the fixture directory.
type manifest struct {
	// Format names the manifest format.
	Format string `json:"format"`
	// Cases lists the fixtures.
	Cases []fixture `json:"cases"`
}

// fixture is a model with input samples and the PyTorch outputs.
type fixture struct {
	// Name names the case.
	Name string `json:"name"`
	// Model is the model kind of the weights, ModelA or ModelB.
	Model string `json:"model"`
	// Weights and Data are the file names of the weights and the arrays.
	Weights string `json:"weights"`
	// Data is the file name of the arrays.
	Data string `json:"data"`
	// Height is the grid height in macroblocks.
	Height int `json:"height"`
	// GridWidth is the grid width in macroblocks.
	GridWidth int `json:"grid_width"`
	// Samples is the number of samples.
	Samples int `json:"samples"`
	// Arrays lists the arrays of the data file.
	Arrays []array `json:"arrays"`
}

// array is an array of a data file.
type array struct {
	// Name names the array: x, s, mask, z or p.
	Name string `json:"name"`
	// Dtype is the NumPy type: "<f2", "<f4" or "|u1".
	Dtype string `json:"dtype"`
	// Shape is the shape, samples first.
	Shape []int `json:"shape"`
	// Offset is the byte offset in the data file.
	Offset int `json:"offset"`
}

// load returns the values of an array as float32, per sample.
func (a array) load(data []byte, samples int) (out [][]float32) {
	size := 1
	for _, s := range a.Shape[1:] {
		size *= s
	}
	width := map[string]int{"<f2": 2, "<f4": 4, "|u1": 1}[a.Dtype]
	for k := range samples {
		v := make([]float32, size)
		for i := range v {
			off := a.Offset + (k*size+i)*width
			switch a.Dtype {
			case "<f2":
				v[i] = f16.Float16(binary.LittleEndian.Uint16(data[off:])).Float32()
			case "<f4":
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off:]))
			default:
				v[i] = float32(data[off])
			}
		}
		out = append(out, v)
	}
	return
}

func TestFixtures(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join(fixtures, "fixtures.json"))
	require.NoError(t, err)
	var m manifest
	require.NoError(t, json.Unmarshal(raw, &m))
	require.Equal(t, "m2vconceal nn fixtures 1", m.Format)
	require.NotEmpty(t, m.Cases)
	kinds := map[string]bool{}
	for _, tc := range m.Cases {
		kinds[tc.Model] = true
	}
	// Both kinds of model have fixtures.
	require.Equal(t, map[string]bool{nn.ModelA: true, nn.ModelB: true}, kinds)
	for _, tc := range m.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			t.Parallel()

			f, err := os.Open(filepath.Join(fixtures, tc.Weights))
			require.NoError(t, err)
			defer f.Close()
			w, err := nn.Read(f)
			require.NoError(t, err)
			require.Equal(t, tc.Model, w.Header.Model)
			data, err := os.ReadFile(filepath.Join(fixtures, tc.Data))
			require.NoError(t, err)
			arrays := map[string][][]float32{}
			for _, a := range tc.Arrays {
				require.Equal(t, tc.Samples, a.Shape[0], a.Name)
				arrays[a.Name] = a.load(data, tc.Samples)
			}
			require.Positive(t, tc.Height)
			require.Positive(t, tc.GridWidth)
			n := tc.Height * tc.GridWidth
			for _, bands := range []int{1, 3} {
				model := nn.New(w, bands)
				defer model.Close()
				// dz and dp compare Go with PyTorch; dGo and dTorch compare
				// the logits of each with the float64 reference.
				var dz, dp, dGo, dTorch float64
				got := make([]float32, n)
				for k := range tc.Samples {
					x, s := arrays["x"][k], arrays["s"][k]
					mask := make([]bool, n)
					for i, v := range arrays["mask"][k] {
						mask[i] = v != 0
					}
					require.NoError(t, model.Logits(tc.Height, tc.GridWidth, x, s, got))
					ref, _ := reference(w, tc.Height, tc.GridWidth, x, s, nil)
					for i, r := range ref {
						dGo = max(dGo, math.Abs(float64(got[i])-r))
						dTorch = max(dTorch, math.Abs(float64(arrays["z"][k][i])-r))
					}
					for i, z := range arrays["z"][k] {
						dz = max(dz, math.Abs(float64(got[i]-z)))
					}
					require.NoError(t, model.Forward(tc.Height, tc.GridWidth, x, s, mask, got))
					for i, p := range arrays["p"][k] {
						dp = max(dp, math.Abs(float64(got[i]-p)))
					}
				}
				t.Logf("bands %d: max absolute difference to PyTorch: logits %.3g, p %.3g; logits to float64: Go %.3g, PyTorch %.3g",
					bands, dz, dp, dGo, dTorch)
				assert.LessOrEqual(t, dz, tolerance)
				assert.LessOrEqual(t, dp, tolerance)
			}
		})
	}
}
