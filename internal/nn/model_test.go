package nn_test

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/aethiopicuschan/m2vconceal/internal/nn"
)

// tolerance is the largest absolute difference to the reference or to
// PyTorch allowed.
const tolerance = 1e-5

// maxDiff returns the largest absolute difference between got and want.
func maxDiff(got []float32, want []float64) (d float64) {
	for i, v := range want {
		d = max(d, math.Abs(float64(got[i])-v))
	}
	return
}

func TestForwardReference(t *testing.T) {
	t.Parallel()

	testcases := []struct {
		name          string
		model         config
		height, width int
		bands         int
	}{
		{name: "one macroblock", model: config{cin: 1, scalars: 1, width: 1, dilations: []int{1}}, height: 1, width: 1, bands: 1},
		{name: "one row", model: config{cin: 2, scalars: 3, width: 4, dilations: []int{1, 2}}, height: 1, width: 7, bands: 3},
		{name: "one column", model: config{cin: 5, scalars: 2, width: 6, dilations: []int{1, 3}}, height: 6, width: 1, bands: 2},
		{name: "grid smaller than the dilation", model: config{cin: 21, scalars: 16, width: 8, dilations: []int{1, 2, 4, 8, 16, 1}}, height: 7, width: 9, bands: 1},
		{name: "width twice the dilation", model: config{cin: 3, scalars: 4, width: 7, dilations: []int{2, 3}}, height: 6, width: 6, bands: 4},
		{name: "width not a multiple of four", model: config{cin: 7, scalars: 5, width: 13, dilations: []int{1, 2, 1}}, height: 11, width: 13, bands: 3},
		{name: "channels not a multiple of four", model: config{cin: 22, scalars: 17, width: 10, dilations: []int{1, 2, 4}}, height: 9, width: 18, bands: 5},
		{name: "more bands than rows", model: config{cin: 4, scalars: 2, width: 4, dilations: []int{1}}, height: 3, width: 8, bands: 6},
		{name: "full size", model: config{cin: 21, scalars: 16, width: 24, dilations: []int{1, 2, 4, 8, 16, 1}}, height: 68, width: 90, bands: 4},
	}
	for i, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			rng := rand.New(rand.NewPCG(uint64(i), 7))
			w := randomWeights(rng, tc.model)
			x, s, mask := randomInput(rng, tc.model, tc.height, tc.width)
			z, p := reference(w, tc.height, tc.width, x, s, mask)
			_, pAll := reference(w, tc.height, tc.width, x, s, nil)
			for _, bands := range []int{1, tc.bands} {
				m := nn.New(w, bands)
				defer m.Close()
				got := make([]float32, tc.height*tc.width)
				require.NoError(t, m.Logits(tc.height, tc.width, x, s, got))
				d := maxDiff(got, z)
				t.Logf("bands %d: max logit difference %.3g", bands, d)
				assert.LessOrEqual(t, d, tolerance)
				require.NoError(t, m.Forward(tc.height, tc.width, x, s, mask, got))
				assert.LessOrEqual(t, maxDiff(got, p), tolerance)
				for j, keep := range mask {
					if !keep {
						assert.Zero(t, got[j])
					}
				}
				require.NoError(t, m.Forward(tc.height, tc.width, x, s, nil, got))
				assert.LessOrEqual(t, maxDiff(got, pAll), tolerance)
			}
		})
	}
}

func TestForwardSizes(t *testing.T) {
	t.Parallel()

	// One model runs grids that grow, shrink and change shape; every call
	// matches the reference.
	c := config{cin: 6, scalars: 3, width: 9, dilations: []int{1, 4, 2}}
	rng := rand.New(rand.NewPCG(11, 12))
	w := randomWeights(rng, c)
	m := nn.New(w, 3)
	defer m.Close()
	for _, size := range [][2]int{{4, 5}, {12, 17}, {2, 3}, {17, 12}, {1, 30}, {12, 17}} {
		x, s, mask := randomInput(rng, c, size[0], size[1])
		_, want := reference(w, size[0], size[1], x, s, mask)
		got := make([]float32, size[0]*size[1])
		require.NoError(t, m.Forward(size[0], size[1], x, s, mask, got))
		assert.LessOrEqual(t, maxDiff(got, want), tolerance, "%v", size)
	}
}

func TestForwardErrors(t *testing.T) {
	t.Parallel()

	c := config{cin: 2, scalars: 3, width: 4, dilations: []int{1}}
	w := randomWeights(rand.New(rand.NewPCG(5, 6)), c)
	testcases := []struct {
		name          string
		height, width int
		x, s          []float32
		mask          []bool
		out           []float32
		want          string
	}{
		{name: "no rows", height: 0, width: 4, want: "grid of 4x0"},
		{name: "no columns", height: 3, width: 0, want: "grid of 0x3"},
		{name: "huge grid", height: 1 << 20, width: 1 << 20, want: "grid of"},
		{name: "inputs", height: 2, width: 3, x: make([]float32, 11), s: make([]float32, 3), out: make([]float32, 6), want: "11 input values, want 12"},
		{name: "scalars", height: 2, width: 3, x: make([]float32, 12), s: make([]float32, 4), out: make([]float32, 6), want: "4 scalars, want 3"},
		{name: "mask", height: 2, width: 3, x: make([]float32, 12), s: make([]float32, 3), mask: make([]bool, 5), out: make([]float32, 6), want: "mask of 5 values, want 6"},
		{name: "output", height: 2, width: 3, x: make([]float32, 12), s: make([]float32, 3), out: make([]float32, 7), want: "output of 7 values, want 6"},
	}
	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			err := nn.New(w, 1).Forward(tc.height, tc.width, tc.x, tc.s, tc.mask, tc.out)
			require.ErrorIs(t, err, nn.ErrInput)
			assert.ErrorContains(t, err, tc.want)
		})
	}
}

func TestClose(t *testing.T) {
	t.Parallel()

	c := config{cin: 3, scalars: 2, width: 4, dilations: []int{1, 2}}
	rng := rand.New(rand.NewPCG(8, 9))
	w := randomWeights(rng, c)
	x, s, mask := randomInput(rng, c, 6, 5)
	_, want := reference(w, 6, 5, x, s, mask)
	m := nn.New(w, 4)
	assert.Equal(t, 4, m.Bands())
	exited := nn.Exited(m)
	m.Close()
	// Close stops the workers.
	assert.Eventually(t, func() (ok bool) {
		ok = closed(exited)
		return
	}, time.Second, time.Millisecond)
	m.Close()
	assert.Equal(t, 1, m.Bands())
	assert.True(t, closed(nn.Exited(m)))
	// A closed Model still works, on the calling goroutine.
	got := make([]float32, 30)
	require.NoError(t, m.Forward(6, 5, x, s, mask, got))
	assert.LessOrEqual(t, maxDiff(got, want), tolerance)
	assert.Equal(t, 1, nn.New(w, 0).Bands())
}

// closed reports whether c is closed.
func closed(c <-chan struct{}) (ok bool) {
	select {
	case <-c:
		ok = true
	default:
	}
	return
}

// startModel runs a Model with 8 bands once and drops it. It returns a
// channel that is closed once the workers of the Model have returned.
func startModel(t *testing.T, w *nn.Weights) (exited <-chan struct{}) {
	m := nn.New(w, 8)
	require.Equal(t, 8, m.Bands())
	require.NoError(t, m.Forward(8, 2, make([]float32, 32), make([]float32, 2), nil, make([]float32, 16)))
	exited = nn.Exited(m)
	// The workers run while the Model is reachable.
	time.Sleep(10 * time.Millisecond)
	require.False(t, closed(exited))
	runtime.KeepAlive(m)
	return
}

func TestCleanup(t *testing.T) {
	t.Parallel()

	c := config{cin: 2, scalars: 2, width: 4, dilations: []int{1}}
	w := randomWeights(rand.New(rand.NewPCG(10, 11)), c)
	exited := startModel(t, w)
	// An unreachable Model stops its workers.
	assert.Eventually(t, func() (ok bool) {
		runtime.GC()
		ok = closed(exited)
		return
	}, 5*time.Second, 10*time.Millisecond)
}

func TestForwardAllocations(t *testing.T) {
	// No t.Parallel: testing.AllocsPerRun needs a sequential test.
	c := config{cin: 21, scalars: 16, width: 8, dilations: []int{1, 2, 4}}
	rng := rand.New(rand.NewPCG(13, 14))
	w := randomWeights(rng, c)
	x, s, mask := randomInput(rng, c, 20, 30)
	out := make([]float32, 600)
	for _, bands := range []int{1, 4} {
		m := nn.New(w, bands)
		defer m.Close()
		require.NoError(t, m.Forward(20, 30, x, s, mask, out))
		allocs := testing.AllocsPerRun(20, func() {
			_ = m.Forward(20, 30, x, s, mask, out)
		})
		assert.Zero(t, allocs, "bands %d", bands)
	}
}
